// Direct3D 11 renderer on the immediate context
#include "gpu/backend.h"
#include "gpu/backend_common.h"
#include "gpu/recipes.h"
#include "gpu/compiler.h"
#include "gpu/latency.h"
#include "gpu/screenshot.h"
#include "gpu/shaders.h"
#include "gpu/texturedumper.h"
#include "gpu/xenos_format.h"

#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "app/app.h"
#include "backends/imgui_impl_dx11.h"
#include "backends/imgui_impl_win32.h"
#include "core/diag.h"
#include "core/log.h"
#include "imgui.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

using Microsoft::WRL::ComPtr;

constexpr int kFrames = 3;  // frames in flight, as D3D12
constexpr uint32_t kDataRing = 256u << 20;
constexpr uint32_t kConstRing = 16u << 20;
constexpr uint32_t kDrawData = 16u << 20;
constexpr uint32_t kDrawConsts = 64u << 10;
constexpr uint32_t kCbAlign = 256;  // offsets in 16-constant steps
constexpr uint32_t kVsTextures = 16;
constexpr uint32_t kPsTextures = 32;
constexpr uint32_t kConstBytes = 256 * 16;
constexpr uint32_t kEdramTiles = 2048;
constexpr uint32_t kTileRows = 16;
constexpr DXGI_FORMAT kSwapFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr DXGI_FORMAT kDepthFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
constexpr uint32_t kIdentitySwizzle = 0 | 1 << 3 | 2 << 6 | 3 << 9;
constexpr uint32_t kRedBlueSwizzle = 2 | 1 << 3 | 0 << 6 | 3 << 9;

// b0 stage floats, b1 flow, b2 draw
enum : uint32_t { kCbFloats, kCbFlow, kCbDraw, kCbFetch, kCbSwizzles, kCbCount };

// anti latency fence, with D3D11.3 fences
class FenceWaiter final : public latency::FrameFence {
public:
    explicit FenceWaiter(ComPtr<ID3D11Fence> fence)
        : fence_(std::move(fence)), event_(CreateEventW(nullptr, FALSE, FALSE, nullptr)) {}
    ~FenceWaiter() override { CloseHandle(event_); }
    void Wait(uint64_t value) override {
        if (fence_->GetCompletedValue() < value && SUCCEEDED(fence_->SetEventOnCompletion(value, event_))) {
            WaitForSingleObject(event_, INFINITE);
        }
    }

private:
    ComPtr<ID3D11Fence> fence_;
    HANDLE event_;
};

// D3D11 compare = console's + 1; depth stored reversed
D3D11_COMPARISON_FUNC Compare(uint32_t f) { return D3D11_COMPARISON_FUNC(f + 1); }
D3D11_COMPARISON_FUNC ReversedCompare(uint32_t f) {
    static const uint8_t kSwap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return Compare(kSwap[f & 7]);
}

D3D11_BLEND BlendFactor(uint32_t f, bool alpha) {
    switch (f) {
        case 0: return D3D11_BLEND_ZERO;
        case 1: return D3D11_BLEND_ONE;
        case 4: return alpha ? D3D11_BLEND_SRC_ALPHA : D3D11_BLEND_SRC_COLOR;
        case 5: return alpha ? D3D11_BLEND_INV_SRC_ALPHA : D3D11_BLEND_INV_SRC_COLOR;
        case 6: return D3D11_BLEND_SRC_ALPHA;
        case 7: return D3D11_BLEND_INV_SRC_ALPHA;
        case 8: return alpha ? D3D11_BLEND_DEST_ALPHA : D3D11_BLEND_DEST_COLOR;
        case 9: return alpha ? D3D11_BLEND_INV_DEST_ALPHA : D3D11_BLEND_INV_DEST_COLOR;
        case 10: return D3D11_BLEND_DEST_ALPHA;
        case 11: return D3D11_BLEND_INV_DEST_ALPHA;
        case 12:
        case 14: return D3D11_BLEND_BLEND_FACTOR;
        case 13:
        case 15: return D3D11_BLEND_INV_BLEND_FACTOR;
        case 16: return D3D11_BLEND_SRC_ALPHA_SAT;
        default: return D3D11_BLEND_ONE;
    }
}

D3D11_BLEND_OP BlendOp(uint32_t f) {
    switch (f) {
        case 1: return D3D11_BLEND_OP_SUBTRACT;
        case 2: return D3D11_BLEND_OP_MIN;
        case 3: return D3D11_BLEND_OP_MAX;
        case 4: return D3D11_BLEND_OP_REV_SUBTRACT;
        default: return D3D11_BLEND_OP_ADD;
    }
}

D3D11_TEXTURE_ADDRESS_MODE AddressMode(uint32_t clamp) {
    switch (clamp) {
        case 0: return D3D11_TEXTURE_ADDRESS_WRAP;
        case 1: return D3D11_TEXTURE_ADDRESS_MIRROR;
        case 3:
        case 5:
        case 7: return D3D11_TEXTURE_ADDRESS_MIRROR_ONCE;
        case 6: return D3D11_TEXTURE_ADDRESS_BORDER;
        default: return D3D11_TEXTURE_ADDRESS_CLAMP;
    }
}

// 3 bits a component
uint32_t Swizzle(const xenos::TextureFetch& t) {
    return uint32_t(t.swizzle[0]) | uint32_t(t.swizzle[1]) << 3 | uint32_t(t.swizzle[2]) << 6 |
           uint32_t(t.swizzle[3]) << 9;
}

struct Edram {
    uint32_t base = 0;
    uint32_t format = 0;
    uint32_t samples = 1;
    uint32_t pitch = 0;
};

struct Target {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11ShaderResourceView> srv;
    bool depth = false;
    Edram surface;
    uint32_t samples = 1;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    float scale = 1;
    DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
};

struct Texture {
    ComPtr<ID3D11Resource> res;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    bool cube = false;
    uint64_t hash = 0;
    uint64_t checked = ~0ull;
    xenos::TextureFetch guest;
    std::vector<xenos::Level> guest_levels;
    uint64_t next_hash = 0;
    uint64_t hashed_for = ~0ull;
    std::atomic<uint32_t> next_state = 0;
    uint32_t stable = 0;
    bool watched = false;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint64_t pack_key = 0;
    uint32_t pack_gen = 0;
    Texture* swap = nullptr;
    ComPtr<ID3D11ShaderResourceView> views[3];
};

// pool thread, or the render thread when wanted first
enum HashState : uint32_t { kHashWaiting, kHashTaken, kHashDone };

struct Resolved {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    std::vector<ComPtr<ID3D11RenderTargetView>> rtv;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0;
    uint32_t height = 0;
    float scale = 1;
    uint32_t faces = 1;
    int32_t copied = -1;  // block compressed fetches may read it
};

constexpr uint32_t kReadSlots = 4;  // frames in flight plus one

// CPU-read texture: resolves copied back to guest memory
struct CpuRead {
    uint32_t fetch[6] = {};
    ComPtr<ID3D11Texture2D> staging[kReadSlots];
    bool pending[kReadSlots] = {};
    float scale[kReadSlots] = {};
    uint32_t next = 0;
};

struct Variant {
    ShaderInfo info;
    std::vector<uint8_t> dxbc;
    std::atomic<bool> building{false};
};

struct DxbcShader final : ShaderHost {
    std::unordered_map<uint64_t, std::unique_ptr<Variant>> variants;
};

DxbcShader& Host(const Shader* s) { return static_cast<DxbcShader&>(*s->host[size_t(ShaderTarget::Dxbc)]); }

void BuildVariant(Variant& v, const std::string& hlsl, const wchar_t* profile) {
    if (!CompileHlsl(hlsl, profile, v.dxbc, ShaderTarget::Dxbc)) v.dxbc.clear();
    v.building.store(false, std::memory_order_release);
}

struct StateKey {
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t color_control = 0;
    uint32_t depth_control = 0;
    uint32_t stencil = 0;
    uint32_t su_mode = 0;
    float poly_offset[2] = {};
};

// dynamic ring: no-overwrite while it fits, then discard
struct Ring {
    ComPtr<ID3D11Buffer> buffer;
    uint32_t size = 0;
    uint32_t at = 0;
    uint8_t* map = nullptr;
    uint64_t epoch = 1;
};

struct Alloc {
    uint32_t offset;
    uint8_t* cpu;
};

// fenced draws: guest memory stays put until the fence passes
constexpr size_t kKeptUploads = 65536;

// kept across frames while its pages go unwritten
struct KeptWatch {
    uint64_t ring = 0;
    bool watched = false;
    uint32_t pa = 0;
    uint32_t bytes = 0;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint32_t rewrites = 0;  // past kRewritesWatched no longer watched
};
constexpr uint32_t kRewritesWatched = 4;

bool KeptUnwritten(KeptWatch& k) {
    if (!k.watched) return false;
    uint64_t writes = mem::Writes();
    if (writes == k.writes_seen) return true;
    if (mem::WriteSum(k.pa, k.bytes) != k.write_sum) {
        k.watched = false;
        k.rewrites++;
        return false;
    }
    k.writes_seen = writes;
    return true;
}

// counts before protection, copy after
void WatchKept(KeptWatch& k, const uint8_t* bytes, uint64_t size) {
    k.watched = false;
    if (!size || size > mem::kPhysicalSize || k.rewrites >= kRewritesWatched) return;
    uint32_t va = uint32_t(bytes - mem::Base());
    if (bytes < mem::Base() || !mem::InPhysical(va)) return;
    k.pa = va & (mem::kPhysicalSize - 1);
    k.bytes = uint32_t(size);
    k.writes_seen = mem::Writes();
    k.write_sum = mem::WriteSum(k.pa, k.bytes);
    k.watched = mem::Watch(k.pa, k.bytes);
}

struct KeptVertices {
    const uint8_t* data = nullptr;
    uint64_t first = 0;
    uint64_t end = 0;
    uint64_t epoch = 0;
    uint32_t offset = 0;
    KeptWatch watch;
};

struct KeptIndices {
    const uint8_t* data = nullptr;
    uint32_t count = 0;
    uint32_t format = 0;  // index32, endian from bit 1
    uint64_t epoch = 0;
    uint32_t offset = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    KeptWatch watch;
};

size_t KeptSlot(const void* data, uint64_t a, uint64_t b) {
    uint64_t h = (uint64_t(reinterpret_cast<uintptr_t>(data)) + a * 31 + b) * 0x9E3779B97F4A7C15ull;
    return size_t(h >> (64 - std::countr_zero(kKeptUploads)));
}

// passes: a strip of four over the viewport
const char* kPassHlsl = R"(
cbuffer P : register(b0) {
    float4 rect;
    float4 opts;
    uint4 swz;
    float4 colour;
#if FILTER
    float4 ramp[256];  // the display's lookup per channel in xyz, shown frames only
#endif
};
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2(id & 1, id >> 1);
    o.p = float4(t.x * 2 - 1, 1 - t.y * 2, 0, 1);
    o.uv = rect.xy + t * rect.zw;
    return o;
}
float4 Swizzle(float4 v) {
    float c[6] = {v.x, v.y, v.z, v.w, 0, 1};
    uint m = swz.x;
    return float4(c[m & 7], c[(m >> 3) & 7], c[(m >> 6) & 7], c[(m >> 9) & 7]);
}
#if MS
Texture2DMS<float4> img : register(t0);
#else
Texture2D<float4> img : register(t0);
SamplerState ls : register(s0);
#endif
float4 resolve(O i) : SV_Target {
    int2 at = int2(i.uv);
#if MS
    float4 c = 0;
    for (uint s = 0; s < uint(opts.x); s++) c += img.Load(at, s);
    c /= opts.x;
#elif FILTER
    float2 size;
    img.GetDimensions(size.x, size.y);
    float4 c = img.SampleLevel(ls, i.uv / size, 0);
#else
    float4 c = img.Load(int3(at, 0));
#endif
    // depth is held reversed
    c = opts.y != 0 ? 1 - c.xxxx : c;
    c.rgb *= opts.z != 0 ? opts.z : 1;
    c *= opts.w != 0 ? opts.w : 1;
    c = Swizzle(c);
#if FILTER
    float3 at8 = saturate(c.rgb) * 255;
    uint3 lo = uint3(at8);
    uint3 hi = min(lo + 1, 255);
    float3 f = at8 - lo;
    c.r = lerp(ramp[lo.r].x, ramp[hi.r].x, f.r);
    c.g = lerp(ramp[lo.g].y, ramp[hi.g].y, f.g);
    c.b = lerp(ramp[lo.b].z, ramp[hi.b].z, f.b);
#endif
    return c;
}
#if !MS
float4 blit(O i) : SV_Target {
    int n = max(int(opts.z), 1);
    float2 px = fwidth(i.uv);
    float4 c = 0;
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) c += img.SampleLevel(ls, i.uv + px * ((float2(x, y) + 0.5) / n - 0.5), 0);
    c /= n * n;
    c.rgb *= opts.w;
    float3 l = saturate(c.rgb);
    if (opts.x > 0) c.rgb = lerp(1.055 * pow(l, 1 / 2.4) - 0.055, l * 12.92, step(l, 0.0031308));
    return float4(c.rgb, opts.y > 0 ? c.a : 1);
}
#endif
float clear_depth(O i) : SV_Depth { return colour.x; }
)";

struct PassConstants {
    float rect[4] = {};
    float opts[4] = {};
    uint32_t swizzle[4] = {kIdentitySwizzle};
    float colour[4] = {};
};

enum class Pass : uint32_t { Resolve, ResolveMs, ResolveFilter, Blit, ClearDepth, Count };

// XEX_PERF, logged once a second
struct Perf {
    uint32_t frames = 0;
    uint32_t draws = 0;
    uint32_t clears = 0;
    uint32_t resolves = 0;
    uint32_t tex_uploads = 0;
    uint64_t tex_bytes = 0;
    uint64_t upload_bytes = 0;
    uint32_t shaders = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
Perf g_perf;

void LogPerf() {
    Perf& p = g_perf;
    p.frames++;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - p.start).count();
    if (secs < 1) return;
    double n = p.frames;
    constexpr double kMb = 1048576.0;
    LOGR("perf: %.1f fps, %.2f ms/frame | per frame %.0f draws, %.1f resolves, %.1f clears, %.1f texture uploads "
         "%.2f MB, %.2f MB uploaded | %u shaders made",
         n / secs, secs * 1000 / n, p.draws / n, p.resolves / n, p.clears / n, p.tex_uploads / n,
         p.tex_bytes / n / kMb, p.upload_bytes / n / kMb, p.shaders);
    p = Perf{};
}

void TakeHash(Texture& tex);

class D3D11Backend final : public Backend {
public:
    ~D3D11Backend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Adopt(Shader& s, const std::string& hlsl) override;
    void Draw(const State& s, const DrawArgs& a) override;
    void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
               const Rect* rect) override;
    void Resolve(const State& s, const ResolveArgs& r) override;
    void Copy(const CopyArgs& c) override;
    void Present(const uint32_t front[6]) override;
    void BeginQuery(uint32_t query) override;
    void EndQuery(uint32_t query) override;
    bool QueryResult(uint32_t query, uint32_t& samples) override;
    bool Lost() override { return lost_.load(std::memory_order_relaxed); }

private:
    bool CreateDevice();
    bool CreateSwapChain();
    bool CreateRings();
    void CreateFrames();
    void WaitFrame(uint32_t f);
    Alloc Upload(Ring& ring, uint32_t size, uint32_t align);
    void Reserve(Ring& ring, uint32_t size);
    void Unmap();

    Target* EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height, bool title = false);
    // capped to the largest texture edge
    float EdgeScale(float scale, uint32_t w, uint32_t h) const {
        return std::min(scale, float(max_size_) / float(std::max(w, h)));
    }
    void MakeTargetViews(Target& t);
    void DropTargets();
    Target* ColorTarget(const State& s, uint32_t i, uint32_t height, bool tested = false);
    Target* DepthTarget(const State& s, uint32_t height, bool title = false);
    uint32_t SpanTiles(const Target& t) const;
    void ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil, const RECT* rect);
    void ClearDepthRect(Target& t, uint32_t flags, float z, uint8_t stencil, const RECT& rect);
    void ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil);
    void ApplySpanClear(Target& t);
    uint32_t Samples(uint32_t want);
    uint32_t HostSamples(uint32_t title) const { return title > 1 ? msaa_ : title; }

    Variant* EnsureVariant(Shader* s, const ShaderOptions& opt);
    Variant* FindVariant(Shader* s, const ShaderOptions& opt);
    void LoadRecipes();
    std::unordered_set<uint64_t> recipes_seen_;  // recorded once (no pipelines here)
    ID3D11VertexShader* VertexShader(const Variant& v);
    ID3D11PixelShader* PixelShader(const Variant& v);
    bool Async() const { return app::Get().async_shaders && !cap_; }
    ID3D11BlendState* BlendState(const StateKey& k);
    ID3D11DepthStencilState* DepthState(const StateKey& k);
    ID3D11RasterizerState* RasterState(const StateKey& k);
    bool EnsurePass(Pass p);

    Resolved* FindResolved(const xenos::TextureFetch& t, const TextureBinding& b);
    ID3D11ShaderResourceView* TextureView(const TextureBinding& b, const uint32_t fetch[6]);
    Texture* EnsureTexture(const xenos::TextureFetch& t);
    Texture* FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t);
    void HashAhead();
    uint64_t NextHash(Texture& tex);
    void CheckBytes(Texture& tex, const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels);
    void UploadTexture(Texture& tex, const xenos::TextureFetch& t);
    void LatchPackKey(Texture& tex, const xenos::TextureFetch& t);
    void LatchPackImage(Texture& tex);
    void CreatePackTexture(Texture& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    ID3D11SamplerState* Sampler(const TextureBinding& b, const uint32_t fetch[6]);
    void BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots);

    struct Bound {
        uint32_t w = 0;
        uint32_t h = 0;
        float scale = 1;
        Target* rt = nullptr;
        Target* ds = nullptr;
        uint32_t colors[4] = {};  // 0 none
    };
    bool BindTargets(const State& s, const ShaderInfo& ps, StateKey& k, Bound& b);
    void RecordRecipe(const State& s, const ShaderOptions& vs_opt, const ShaderOptions* ps_opt, const StateKey& k,
                      const Bound& b, D3D_PRIMITIVE_TOPOLOGY topo,
                      const Variant* vsv, const Variant* psv);
    // same recipe skips the hash
    struct LastRecipe {
        RecipeState r;
        const Variant* vs = nullptr;
        const Variant* ps = nullptr;
    } last_recipe_;
    void FillKeyStates(const State& s, float scale, StateKey& k) const;
    bool UploadIndices(const DrawArgs& a, D3D_PRIMITIVE_TOPOLOGY& topo, uint32_t& count, uint32_t& min,
                       uint32_t& max);
    bool UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max);
    void UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
    void BindConstants(const State& s, const DrawConstants& c);
    void BindFloats(ShaderStage stage, const uint8_t* be, const uint64_t (&read)[2]);
    void BindBuffer(uint32_t stages, uint32_t slot, const void* data, uint32_t size);
    void SetConstantBuffer(ShaderStage stage, uint32_t slot, uint32_t offset, uint32_t size);
    void Unbind();

    Resolved& EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                             uint32_t faces = 1);
    void DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it);
    void DropResolved(uint32_t base);
    void CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r);
    void CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst);
    void LatchCpuRead(const uint32_t fetch[6]);
    void ReadBackResolve(CpuRead& read, Resolved& from);
    void LandCpuReads();
    void SetPass(Pass p, ID3D11ShaderResourceView* src, const PassConstants& c, const D3D11_VIEWPORT& vp,
                 const RECT& scissor, const GammaRamp* ramp = nullptr);
    void RunPass(Pass p, ID3D11RenderTargetView* rtv, ID3D11ShaderResourceView* src, const PassConstants& c,
                 const D3D11_VIEWPORT& vp, const RECT& scissor, const GammaRamp* ramp = nullptr);
    void ResizeSwap();
    void SetGamma(const uint16_t* ramp) override { gamma_.Set(ramp); }
    GammaRamp gamma_;
    void BlitToSwap(ID3D11ShaderResourceView* src, uint32_t swizzle, uint32_t w, uint32_t h);
    void RenderUi();
    void SaveSwap();
    void ShowFrame(const xenos::TextureFetch& t);
    void ApplySettings();

    // F3 capture
    void StartCapture();
    void FinishCapture(const xenos::TextureFetch& front);
    bool CapStep(Target* rt);
    void CapSave(ID3D11ShaderResourceView* srv, uint32_t samples, bool depth, uint32_t w, uint32_t h,
                 const std::string& name);
    void CapSave(Target& t, const std::string& name);
    void CapShader(const Shader* sh, const ShaderOptions& opt, const Variant* v);
    FILE* cap_ = nullptr;
    std::unordered_set<const Variant*> cap_shaders_;
    std::filesystem::path cap_dir_;
    uint32_t cap_i_ = 0;
    Target* cap_rt_ = nullptr;

    ComPtr<IDXGIFactory2> factory_;
    ComPtr<ID3D11Device1> dev_;
    ComPtr<ID3D11DeviceContext1> ctx_;
    ComPtr<ID3D11Device5> dev5_;
    ComPtr<ID3D11DeviceContext4> ctx4_;
    ComPtr<ID3D11Fence> fence_;
    uint64_t fence_value_ = 0;
    std::shared_ptr<latency::FrameFence> latency_fence_;
    ComPtr<IDXGISwapChain1> swap_;
    ComPtr<ID3D11RenderTargetView> bb_rtv_;
    ComPtr<ID3D11Query> frame_done_[kFrames];
    bool frame_issued_[kFrames] = {};
    bool started_ = false;
    bool present_failed_ = false;
    std::atomic<bool> lost_{false};
    uint64_t frame_ = 0;
    uint64_t presents_ = 0;
    bool tearing_ = false;
    uint32_t swap_w_ = 0, swap_h_ = 0;
    uint32_t guest_w_ = 0, guest_h_ = 0;
    float scale_ = 1;
    uint32_t msaa_ = 1;
    uint32_t msaa_set_ = 0;
    uint32_t max_size_ = D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;

    Ring data_;
    Ring consts_;
    ComPtr<ID3D11ShaderResourceView> vertices_view_;

    std::unordered_map<uint64_t, Target> targets_;
    ShrunkTargets shrunk_;
    float drawn_scale_ = 1;  // of the last draw's targets
    // a shrunk scene is stretched back smoothly
    bool Stretched(const xenos::TextureFetch& t) const {
        if (scale_ >= 1) return false;
        auto r = resolved_.find(ResolvedKey(t.base, 0));
        return r != resolved_.end() && r->second.scale < 1 && r->second.format != DXGI_FORMAT_R32_FLOAT;
    }
    // held until the target is next used
    struct SpanClear {
        uint32_t flags = 0;
        float color[4] = {};
        float z = 0;
        uint8_t stencil = 0;
    };
    std::unordered_map<const Target*, SpanClear> span_clears_;
    std::unordered_map<uint64_t, Texture> textures_;
    std::unordered_map<uint64_t, Texture> pack_textures_;
    struct FetchHash {
        size_t operator()(const std::array<uint32_t, 6>& f) const { return size_t(Hash64(f.data(), sizeof(f))); }
    };
    std::unordered_map<std::array<uint32_t, 6>, Texture*, FetchHash> frame_textures_;
    std::vector<Texture*> hash_ahead_;
    std::function<void(size_t)> hash_job_ = [this](size_t i) { TakeHash(*hash_ahead_[i]); };
    WorkPool pool_;  // after what its jobs use, so it stops first
    std::unordered_map<uint64_t, Resolved> resolved_;
    std::unordered_multimap<uint64_t, Resolved> spare_resolved_;
    std::unordered_map<uint32_t, CpuRead> cpu_reads_;
    std::unordered_map<const Variant*, ComPtr<ID3D11VertexShader>> vertex_shaders_;
    std::unordered_map<const Variant*, ComPtr<ID3D11PixelShader>> pixel_shaders_;
    std::unordered_map<uint64_t, ComPtr<ID3D11BlendState>> blend_states_;
    std::unordered_map<uint64_t, ComPtr<ID3D11DepthStencilState>> depth_states_;
    std::unordered_map<uint64_t, ComPtr<ID3D11RasterizerState>> raster_states_;
    std::unordered_map<uint64_t, ComPtr<ID3D11SamplerState>> samplers_;
    ComPtr<ID3D11VertexShader> pass_vs_;
    ComPtr<ID3D11PixelShader> pass_ps_[size_t(Pass::Count)];
    ComPtr<ID3D11SamplerState> linear_;
    ComPtr<ID3D11RasterizerState> pass_raster_;
    ComPtr<ID3D11DepthStencilState> pass_depth_[2];
    std::vector<ComPtr<ID3D11Query>> queries_ = std::vector<ComPtr<ID3D11Query>>(kQuerySlots);
    std::vector<uint8_t> open_ = std::vector<uint8_t>(kQuerySlots);
    std::vector<float> query_scales_ = std::vector<float>(kQuerySlots, 1.0f);

    struct LastVariant {
        Shader* shader = nullptr;
        ShaderOptions opt;
        Variant* variant = nullptr;
    } last_variants_[2];
    struct FetchOpts {
        const ShaderInfo* info = nullptr;
        uint32_t fetch[32][6];
        bool flat[32];
        bool deep[32];
        int8_t exp_adjust[32];
        uint8_t exp_mask[32];
    } fetch_opts_[2];
    // until tex_epoch_ moves
    struct TexSlot {
        const TextureBinding* binding = nullptr;
        uint32_t fetch[6] = {};
        uint64_t epoch = 0;
        ID3D11ShaderResourceView* view = nullptr;
        ID3D11SamplerState* sampler = nullptr;
        uint32_t swizzle = 0;
    } tex_slots_[2][kPsTextures];
    uint64_t tex_epoch_ = 1;
    void FetchOptions(const State& s, const ShaderInfo& info, uint32_t side, ShaderOptions& o);

    // only what differs is set again
    struct Binds {
        ID3D11RenderTargetView* rtv[4] = {};
        ID3D11DepthStencilView* dsv = nullptr;
        D3D11_VIEWPORT viewport{};
        RECT scissor{};
        ID3D11BlendState* blend = nullptr;
        float blend_factor[4] = {};
        ID3D11DepthStencilState* depth = nullptr;
        uint32_t stencil_ref = 0;
        ID3D11RasterizerState* raster = nullptr;
        ID3D11VertexShader* vs = nullptr;
        ID3D11PixelShader* ps = nullptr;
        D3D_PRIMITIVE_TOPOLOGY topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
        uint32_t index_offset = UINT32_MAX;
        uint32_t cb[2][kCbCount][2] = {};  // 0 none
        ID3D11ShaderResourceView* views[2][kPsTextures] = {};
        ID3D11SamplerState* samplers[2][kDxbcSamplers] = {};
        bool valid = false;
    } binds_;
    template <class T>
    bool Latch(T& last, const T& now) {
        bool same = binds_.valid && std::memcmp(&last, &now, sizeof(T)) == 0;
        std::memcpy(&last, &now, sizeof(T));
        return !same;
    }
    // reused while the blocks its shader reads hold
    uint8_t const_last_[2][kConstBytes] = {};
    uint32_t const_offset_[2] = {};
    uint32_t const_size_[2] = {};
    uint64_t const_held_[2][2] = {};
    uint64_t const_epoch_[2] = {};
    struct Held {
        std::vector<uint8_t> bytes;
        uint32_t offset = 0;
        uint64_t epoch = 0;
    };
    Held held_[kCbCount][2];
    std::vector<uint32_t> index_src_;
    std::vector<uint32_t> index_out_;
    std::vector<VertexFetchConstant> stream_consts_;
    std::vector<std::pair<std::pair<const uint8_t*, uint32_t>, uint32_t>> stream_copies_;
    std::vector<KeptVertices> kept_vertices_ = std::vector<KeptVertices>(kKeptUploads);
    std::vector<KeptIndices> kept_indices_ = std::vector<KeptIndices>(kKeptUploads);
    uint64_t draw_fences_ = 0;
    uint64_t upload_epoch_ = 1;

    std::chrono::steady_clock::time_point fps_start_ = std::chrono::steady_clock::now();
    uint32_t fps_frames_ = 0;
    double fps_ = 0;
};

D3D11Backend::~D3D11Backend() {
    if (started_) {
        Unmap();
        ImGui_ImplDX11_Shutdown();
        ctx_->ClearState();
        // D3D11 frees the swap chain only at a flush after its last reference
        bb_rtv_.Reset();
        swap_.Reset();
        ctx_->Flush();
    }
}

bool D3D11Backend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
    if (!CreateDevice() || !CreateSwapChain() || !CreateRings()) return false;
    CreateFrames();
    LoadRecipes();
    if (!EnsurePass(Pass::Resolve)) return false;
    ImGui_ImplDX11_Init(dev_.Get(), ctx_.Get());
    scale_ = std::min(app::RenderScale(guest_h_), float(max_size_) / float(std::max(guest_w_, guest_h_)));
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    ctx_->IASetInputLayout(nullptr);
    ctx_->VSSetShaderResources(kDxbcVertexSlot, 1, vertices_view_.GetAddressOf());
    Unbind();
    LOGR("D3D11: %ux%u title, %ux%u window, render scale %.3f", width, height, swap_w_, swap_h_, scale_);
    started_ = true;
    return true;
}

bool D3D11Backend::CreateDevice() {
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)))) return false;
    // dedicated GPU first on hybrid laptops
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory_.As(&f6))) {
        f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    }
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    D3D_DRIVER_TYPE type = adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE;
    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL got{};
    if (FAILED(D3D11CreateDevice(adapter.Get(), type, nullptr, flags, levels, UINT(std::size(levels)),
                                 D3D11_SDK_VERSION, &dev, &got, &ctx))) {
        LOGE("D3D11: no feature level 11_0 device");
        return false;
    }
    if (FAILED(dev.As(&dev_)) || FAILED(ctx.As(&ctx_))) {
        LOGE("D3D11: Direct3D 11.1 is needed");
        return false;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) adapter->GetDesc1(&ad);
    D3D11_FEATURE_DATA_D3D11_OPTIONS o{};
    dev_->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &o, sizeof(o));
    bool fences = SUCCEEDED(dev_.As(&dev5_)) && SUCCEEDED(ctx_.As(&ctx4_)) &&
                  SUCCEEDED(dev5_->CreateFence(0, D3D11_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)));
    LOGR("D3D11 adapter: %ls, feature level %x, offsets %u, no overwrite %u %u, fences %u",
         adapter ? ad.Description : L"default", uint32_t(got), o.ConstantBufferOffsetting,
         o.MapNoOverwriteOnDynamicConstantBuffer, o.MapNoOverwriteOnDynamicBufferSRV, fences ? 1u : 0u);
    if (!o.ConstantBufferOffsetting || !o.MapNoOverwriteOnDynamicConstantBuffer ||
        !o.MapNoOverwriteOnDynamicBufferSRV) {
        LOGE("D3D11: the driver lacks constant buffer offsets or no overwrite maps");
        return false;
    }
    if (fences) latency_fence_ = std::make_shared<FenceWaiter>(fence_);
    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear;
    return true;
}

bool D3D11Backend::CreateSwapChain() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    swap_w_ = std::max<LONG>(rc.right - rc.left, 1);
    swap_h_ = std::max<LONG>(rc.bottom - rc.top, 1);
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = swap_w_;
    sd.Height = swap_h_;
    sd.Format = kSwapFormat;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kFrames;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    if (FAILED(factory_->CreateSwapChainForHwnd(dev_.Get(), hwnd, &sd, nullptr, nullptr, &swap_))) {
        LOGE("D3D11: no swap chain");
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    ComPtr<ID3D11Texture2D> bb;
    swap_->GetBuffer(0, IID_PPV_ARGS(&bb));
    dev_->CreateRenderTargetView(bb.Get(), nullptr, &bb_rtv_);
    return true;
}

// the data ring is also the index buffer and raw vertex bytes
bool D3D11Backend::CreateRings() {
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = kDataRing;
    d.Usage = D3D11_USAGE_DYNAMIC;
    d.BindFlags = D3D11_BIND_INDEX_BUFFER | D3D11_BIND_SHADER_RESOURCE;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    if (FAILED(dev_->CreateBuffer(&d, nullptr, &data_.buffer))) return false;
    data_.size = kDataRing;
    D3D11_SHADER_RESOURCE_VIEW_DESC raw{};
    raw.Format = DXGI_FORMAT_R32_TYPELESS;
    raw.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    raw.BufferEx.NumElements = kDataRing / 4;
    raw.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
    if (FAILED(dev_->CreateShaderResourceView(data_.buffer.Get(), &raw, &vertices_view_))) return false;
    d.ByteWidth = kConstRing;
    d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    d.MiscFlags = 0;
    if (FAILED(dev_->CreateBuffer(&d, nullptr, &consts_.buffer))) return false;
    consts_.size = kConstRing;
    // full, so the first map is a discard
    data_.at = kDataRing;
    consts_.at = kConstRing;
    return true;
}

void D3D11Backend::CreateFrames() {
    D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
    for (auto& q : frame_done_) dev_->CreateQuery(&qd, &q);
    D3D11_SAMPLER_DESC ls{};
    ls.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    ls.AddressU = ls.AddressV = ls.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    ls.MaxLOD = D3D11_FLOAT32_MAX;
    dev_->CreateSamplerState(&ls, &linear_);
    D3D11_RASTERIZER_DESC rd{};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = TRUE;
    rd.ScissorEnable = TRUE;
    dev_->CreateRasterizerState(&rd, &pass_raster_);
    D3D11_DEPTH_STENCIL_DESC dd{};
    dev_->CreateDepthStencilState(&dd, &pass_depth_[0]);
    dd.DepthEnable = TRUE;
    dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dd.DepthFunc = D3D11_COMPARISON_ALWAYS;
    dd.StencilEnable = TRUE;
    dd.StencilReadMask = dd.StencilWriteMask = 0xFF;
    dd.FrontFace = {D3D11_STENCIL_OP_REPLACE, D3D11_STENCIL_OP_REPLACE, D3D11_STENCIL_OP_REPLACE,
                    D3D11_COMPARISON_ALWAYS};
    dd.BackFace = dd.FrontFace;
    dev_->CreateDepthStencilState(&dd, &pass_depth_[1]);
}

void D3D11Backend::WaitFrame(uint32_t f) {
    if (!frame_issued_[f]) return;
    app::CostTimer timer(app::g_cost.gpu_wait_ns);
    while (ctx_->GetData(frame_done_[f].Get(), nullptr, 0, 0) == S_FALSE) std::this_thread::yield();
    frame_issued_[f] = false;
}

// discarded and restarted when full
void D3D11Backend::Reserve(Ring& ring, uint32_t size) {
    if (ring.at + size <= ring.size) return;
    if (ring.map) ctx_->Unmap(ring.buffer.Get(), 0);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx_->Map(ring.buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        ring.map = nullptr;
        return;
    }
    ring.map = static_cast<uint8_t*>(m.pData);
    ring.at = 0;
    ring.epoch++;
    if (&ring == &data_) upload_epoch_++;
}

Alloc D3D11Backend::Upload(Ring& ring, uint32_t size, uint32_t align) {
    uint32_t at = (ring.at + align - 1) & ~(align - 1);
    if (!ring.map || at + size > ring.size) {
        ring.at = at;
        Reserve(ring, size);
        if (!ring.map) {
            D3D11_MAPPED_SUBRESOURCE m{};
            if (SUCCEEDED(ctx_->Map(ring.buffer.Get(), 0, D3D11_MAP_WRITE_NO_OVERWRITE, 0, &m))) {
                ring.map = static_cast<uint8_t*>(m.pData);
            }
        }
        at = ring.at;
    }
    ring.at = at + size;
    g_perf.upload_bytes += size;
    return {at, ring.map ? ring.map + at : nullptr};
}

void D3D11Backend::Unmap() {
    for (Ring* ring : {&data_, &consts_}) {
        if (!ring->map) continue;
        ctx_->Unmap(ring->buffer.Get(), 0);
        ring->map = nullptr;
    }
}


Target* D3D11Backend::EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height, bool title) {
    if (width == 0) return nullptr;
    uint64_t map_key = TargetMapKey(sf.base, sf.format, sf.samples, depth, width, title);
    Target& t = targets_[map_key];
    float want = title ? 1.0f : depth ? scale_ : shrunk_.Scale(map_key, scale_);
    float scale = EdgeScale(want, width, std::max(height, t.height));
    if (t.tex && t.height >= height && t.scale == scale) return &t;
    Target old = std::move(t);
    t = {};
    t.depth = depth;
    t.surface = sf;
    t.samples = HostSamples(sf.samples);
    t.width = width;
    t.height = std::max(height, old.height);
    t.scale = scale;
    t.fmt = depth ? kDepthFormat : ColorFormat(sf.format);
    t.w = uint32_t(std::ceil(t.width * t.scale));
    t.h = uint32_t(std::ceil(t.height * t.scale));
    D3D11_TEXTURE2D_DESC d{};
    d.Width = std::max(t.w, 1u);
    d.Height = std::max(t.h, 1u);
    d.MipLevels = 1;
    d.ArraySize = 1;
    d.Format = depth ? DXGI_FORMAT_R32G8X24_TYPELESS : ColorResourceFormat(sf.format);
    d.SampleDesc.Count = t.samples;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | (depth ? D3D11_BIND_DEPTH_STENCIL : D3D11_BIND_RENDER_TARGET);
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &t.tex))) {
        LOGE("D3D11: target %ux%u format %u failed", t.w, t.h, sf.format);
        span_clears_.erase(&t);
        targets_.erase(map_key);
        return nullptr;
    }
    MakeTargetViews(t);
    if (depth) {
        ctx_->ClearDepthStencilView(t.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 0, 0);
    } else {
        float black[4] = {};
        ctx_->ClearRenderTargetView(t.rtv.Get(), black);
    }
    // a grown target keeps what was drawn
    if (old.tex && t.samples == 1 && old.fmt == t.fmt && old.scale == t.scale) {
        D3D11_BOX box{0, 0, 0, old.w, old.h, 1};
        ctx_->CopySubresourceRegion(t.tex.Get(), 0, 0, 0, 0, old.tex.Get(), 0, &box);
    }
    Unbind();
    return &t;
}

void D3D11Backend::MakeTargetViews(Target& t) {
    bool ms = t.samples > 1;
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.ViewDimension = ms ? D3D11_SRV_DIMENSION_TEXTURE2DMS : D3D11_SRV_DIMENSION_TEXTURE2D;
    sv.Texture2D.MipLevels = 1;
    if (t.depth) {
        D3D11_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = kDepthFormat;
        dv.ViewDimension = ms ? D3D11_DSV_DIMENSION_TEXTURE2DMS : D3D11_DSV_DIMENSION_TEXTURE2D;
        dev_->CreateDepthStencilView(t.tex.Get(), &dv, &t.dsv);
        sv.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    } else {
        D3D11_RENDER_TARGET_VIEW_DESC rv{};
        rv.Format = t.fmt;
        rv.ViewDimension = ms ? D3D11_RTV_DIMENSION_TEXTURE2DMS : D3D11_RTV_DIMENSION_TEXTURE2D;
        dev_->CreateRenderTargetView(t.tex.Get(), &rv, &t.rtv);
        sv.Format = ColorReadFormat(t.surface.format);
    }
    dev_->CreateShaderResourceView(t.tex.Get(), &sv, &t.srv);
}

// fewer until every format supports them; 0 is 1
uint32_t D3D11Backend::Samples(uint32_t want) {
    static constexpr DXGI_FORMAT kFormats[] = {
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16_FLOAT,   DXGI_FORMAT_R16G16B16A16_FLOAT,  DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R32G32_FLOAT,   DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    };
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](DXGI_FORMAT f) {
        UINT levels = 0;
        return SUCCEEDED(dev_->CheckMultisampleQualityLevels(f, n, &levels)) && levels;
    };
    while (n > 1 && !std::all_of(std::begin(kFormats), std::end(kFormats), has)) n /= 2;
    LOGR("D3D11: MSAA %ux (asked %u)", n, want);
    return n;
}

void D3D11Backend::DropTargets() {
    targets_.clear();
    span_clears_.clear();
    cap_rt_ = nullptr;
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    Unbind();
}

Target* D3D11Backend::ColorTarget(const State& s, uint32_t i, uint32_t height, bool tested) {
    uint32_t info = ColorInfo(s, i);
    Edram sf{Bits(info, 0, 12), EdramColorFormat(Bits(info, 16, 4)), SurfaceSamples(s), SurfacePitch(s)};
    if (tested && scale_ < 1) shrunk_.Tested(TargetMapKey(sf.base, sf.format, sf.samples, false, TargetWidth(s), 0));
    return EnsureTarget(sf, false, TargetWidth(s), height);
}

Target* D3D11Backend::DepthTarget(const State& s, uint32_t height, bool title) {
    uint32_t info = s.Reg(kRbDepthInfo);
    Edram sf{Bits(info, 0, 12), Bits(info, 16, 1), SurfaceSamples(s), SurfacePitch(s)};
    return EnsureTarget(sf, true, TargetWidth(s), height, title);
}

// EDRAM tiles: 80x16 32-bit samples, 40x16 64-bit
uint32_t D3D11Backend::SpanTiles(const Target& t) const {
    const Edram& sf = t.surface;
    uint32_t tile_w = !t.depth && WideColor(sf.format) ? 40 : 80;
    uint32_t sx = sf.samples == 4 ? 2 : 1;
    uint32_t sy = sf.samples >= 2 ? 2 : 1;
    uint32_t cols = (sf.pitch * sx + tile_w - 1) / tile_w;
    uint32_t rows = (t.height * sy + kTileRows - 1) / kTileRows;
    return cols * rows;
}

void D3D11Backend::ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil,
                               const RECT* rect) {
    if (auto held = span_clears_.find(&t); held != span_clears_.end()) {
        if (rect) {
            ApplySpanClear(t);
        } else {
            uint32_t colors = flags & kClearColors ? kClearColors : 0;
            held->second.flags &= ~(t.depth ? flags & (kClearZ | kClearStencil) : colors);
            if (!held->second.flags) span_clears_.erase(held);
        }
    }
    if (t.depth) {
        uint32_t f = ((flags & kClearZ) ? D3D11_CLEAR_DEPTH : 0) | ((flags & kClearStencil) ? D3D11_CLEAR_STENCIL : 0);
        if (!f) return;
        // depth held reversed
        if (rect) {
            ClearDepthRect(t, flags, 1 - z, stencil, *rect);
        } else {
            ctx_->ClearDepthStencilView(t.dsv.Get(), f, 1 - z, stencil);
        }
    } else if (flags & kClearColors) {
        if (rect) {
            ctx_->ClearView(t.rtv.Get(), color, rect, 1);
        } else {
            ctx_->ClearRenderTargetView(t.rtv.Get(), color);
        }
    }
}

// D3D11 clears depth only whole: rects are drawn over
void D3D11Backend::ClearDepthRect(Target& t, uint32_t flags, float z, uint8_t stencil, const RECT& rect) {
    if (!EnsurePass(Pass::ClearDepth)) return;
    PassConstants c;
    c.colour[0] = z;
    D3D11_DEPTH_STENCIL_DESC dd{};
    pass_depth_[1]->GetDesc(&dd);
    dd.DepthWriteMask = (flags & kClearZ) ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
    dd.StencilWriteMask = (flags & kClearStencil) ? 0xFF : 0;
    ComPtr<ID3D11DepthStencilState> state;
    dev_->CreateDepthStencilState(&dd, &state);
    D3D11_VIEWPORT vp{0, 0, float(t.w), float(t.h), 0, 1};
    SetPass(Pass::ClearDepth, nullptr, c, vp, rect);
    ctx_->OMSetRenderTargets(0, nullptr, t.dsv.Get());
    ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
    ctx_->OMSetDepthStencilState(state.Get(), stencil);
    ctx_->Draw(4, 0);
    Unbind();
}

// clearing EDRAM clears every target in the range
void D3D11Backend::ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil) {
    uint32_t first = cleared.surface.base;
    uint32_t last = std::min(first + SpanTiles(cleared), kEdramTiles);
    for (auto& [key, t] : targets_) {
        uint32_t base = t.surface.base;
        if (&t == &cleared || t.depth != cleared.depth || base < first || base >= last) continue;
        SpanClear& held = span_clears_[&t];
        held.flags |= flags;
        if (flags & kClearColors) std::copy_n(color, 4, held.color);
        if (flags & kClearZ) held.z = z;
        if (flags & kClearStencil) held.stencil = stencil;
    }
}

void D3D11Backend::ApplySpanClear(Target& t) {
    auto held = span_clears_.find(&t);
    if (held == span_clears_.end()) return;
    SpanClear c = held->second;
    span_clears_.erase(held);
    ClearTarget(t, c.flags, c.color, c.z, c.stencil, nullptr);
}


void D3D11Backend::Adopt(Shader& s, const std::string&) {
    auto& host = s.host[size_t(ShaderTarget::Dxbc)];
    if (!host) host = std::make_unique<DxbcShader>();
}

Variant* D3D11Backend::EnsureVariant(Shader* s, const ShaderOptions& opt) {
    LastVariant& last = last_variants_[s->stage == ShaderStage::Vertex ? 0 : 1];
    if (last.shader != s || std::memcmp(&last.opt, &opt, sizeof(opt)) != 0) {
        last.variant = FindVariant(s, opt);
        last.shader = s;
        last.opt = opt;
    }
    if (last.variant->building.load(std::memory_order_acquire)) return nullptr;
    return last.variant->dxbc.empty() ? nullptr : last.variant;
}

Variant* D3D11Backend::FindVariant(Shader* s, const ShaderOptions& opt) {
    uint64_t key = Hash64(&opt, sizeof(opt), s->hash);
    auto& v = Host(s).variants[key];
    if (v) return v.get();
    v = std::make_unique<Variant>();
    std::string hlsl = TranslateShader(s->stage, s->code.data(), s->code.size(), opt, v->info, ShaderTarget::Dxbc);
    const wchar_t* profile = s->stage == ShaderStage::Vertex ? L"vs_5_0" : L"ps_5_0";
    g_perf.shaders++;
    if (FindHlsl(hlsl, profile, v->dxbc, ShaderTarget::Dxbc)) return v.get();
    if (Async()) {
        v->building = true;
        Post([variant = v.get(), hlsl = std::move(hlsl), profile] { BuildVariant(*variant, hlsl, profile); });
    } else {
        BuildVariant(*v, hlsl, profile);
    }
    return v.get();
}

// earlier runs' variants, compiled before the first frame
void D3D11Backend::LoadRecipes() {
    auto start = std::chrono::steady_clock::now();
    Recipes& store = Recipes::Shared();
    std::vector<Recipes::Recipe> recipes = store.Load(ShaderTarget::Dxbc);
    std::vector<std::pair<size_t, size_t>> uses;
    size_t compiled = 0;
    auto run = [this](size_t n, const std::function<void(size_t)>& job) { pool_.Run(n, job); };
    size_t variants = store.Build(recipes, ShaderTarget::Dxbc, run, uses, compiled).size();
    PrecompileSources(ShaderTarget::Dxbc);
    auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    LOGR("D3D11: %zu variant recipes (%zu compiled) in %lld ms", variants, compiled,
         static_cast<long long>(took.count()));
}

ID3D11VertexShader* D3D11Backend::VertexShader(const Variant& v) {
    auto [it, added] = vertex_shaders_.try_emplace(&v);
    if (added && FAILED(dev_->CreateVertexShader(v.dxbc.data(), v.dxbc.size(), nullptr, &it->second))) {
        LOGE("D3D11: vertex shader failed");
    }
    return it->second.Get();
}

ID3D11PixelShader* D3D11Backend::PixelShader(const Variant& v) {
    auto [it, added] = pixel_shaders_.try_emplace(&v);
    if (added && FAILED(dev_->CreatePixelShader(v.dxbc.data(), v.dxbc.size(), nullptr, &it->second))) {
        LOGE("D3D11: pixel shader failed");
    }
    return it->second.Get();
}

ID3D11BlendState* D3D11Backend::BlendState(const StateKey& k) {
    uint64_t key = Hash64(k.blend, sizeof(k.blend), uint64_t(k.color_mask) << 32 | k.color_control);
    auto& state = blend_states_[key];
    if (state) return state.Get();
    D3D11_BLEND_DESC d{};
    d.AlphaToCoverageEnable = Bits(k.color_control, 4, 1);
    d.IndependentBlendEnable = TRUE;
    // a zero factor is no D3D11_BLEND
    for (D3D11_RENDER_TARGET_BLEND_DESC& rt : d.RenderTarget) {
        rt = {FALSE, D3D11_BLEND_ONE, D3D11_BLEND_ZERO, D3D11_BLEND_OP_ADD, D3D11_BLEND_ONE, D3D11_BLEND_ZERO,
              D3D11_BLEND_OP_ADD, 0};
    }
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t b = k.blend[i];
        D3D11_RENDER_TARGET_BLEND_DESC& rt = d.RenderTarget[i];
        rt.SrcBlend = BlendFactor(Bits(b, 0, 5), false);
        rt.BlendOp = BlendOp(Bits(b, 5, 3));
        rt.DestBlend = BlendFactor(Bits(b, 8, 5), false);
        rt.SrcBlendAlpha = BlendFactor(Bits(b, 16, 5), true);
        rt.BlendOpAlpha = BlendOp(Bits(b, 21, 3));
        rt.DestBlendAlpha = BlendFactor(Bits(b, 24, 5), true);
        // one, zero, add on both = no blending
        rt.BlendEnable = (b & 0x1FFF1FFF) != 0x00010001;
        rt.RenderTargetWriteMask = UINT8(Bits(k.color_mask, 4 * i, 4));
    }
    dev_->CreateBlendState(&d, &state);
    return state.Get();
}

ID3D11DepthStencilState* D3D11Backend::DepthState(const StateKey& k) {
    uint64_t key = uint64_t(k.depth_control) | uint64_t(k.stencil) << 32;
    auto& state = depth_states_[key];
    if (state) return state.Get();
    uint32_t c = k.depth_control;
    D3D11_DEPTH_STENCIL_DESC d{};
    d.DepthEnable = Bits(c, 1, 1);
    d.DepthWriteMask = Bits(c, 2, 1) ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
    d.DepthFunc = ReversedCompare(Bits(c, 4, 3));
    d.StencilEnable = Bits(c, 0, 1);
    d.StencilReadMask = UINT8(Bits(k.stencil, 0, 8));
    d.StencilWriteMask = UINT8(Bits(k.stencil, 8, 8));
    auto face = [&](uint32_t at, D3D11_DEPTH_STENCILOP_DESC& f) {
        f.StencilFunc = Compare(Bits(c, at, 3));
        f.StencilFailOp = D3D11_STENCIL_OP(Bits(c, at + 3, 3) + 1);
        f.StencilPassOp = D3D11_STENCIL_OP(Bits(c, at + 6, 3) + 1);
        f.StencilDepthFailOp = D3D11_STENCIL_OP(Bits(c, at + 9, 3) + 1);
    };
    face(8, d.FrontFace);
    face(Bits(c, 7, 1) ? 20 : 8, d.BackFace);
    dev_->CreateDepthStencilState(&d, &state);
    return state.Get();
}

ID3D11RasterizerState* D3D11Backend::RasterState(const StateKey& k) {
    uint64_t key = Hash64(k.poly_offset, sizeof(k.poly_offset), k.su_mode);
    auto& state = raster_states_[key];
    if (state) return state.Get();
    uint32_t m = k.su_mode;
    D3D11_RASTERIZER_DESC d{};
    d.FillMode = Bits(m, 3, 2) && Bits(m, 5, 3) == 1 ? D3D11_FILL_WIREFRAME : D3D11_FILL_SOLID;
    d.CullMode = Bits(m, 0, 1) ? D3D11_CULL_FRONT : (Bits(m, 1, 1) ? D3D11_CULL_BACK : D3D11_CULL_NONE);
    d.FrontCounterClockwise = !Bits(m, 2, 1);
    if (Bits(m, 11, 2)) {
        // 24-bit depth units, negated for reversed depth
        d.DepthBias = -int32_t(k.poly_offset[1] * 16777216.0f);
        d.SlopeScaledDepthBias = -k.poly_offset[0];
    }
    d.DepthClipEnable = TRUE;
    d.ScissorEnable = TRUE;
    d.MultisampleEnable = Bits(m, 15, 1);
    dev_->CreateRasterizerState(&d, &state);
    return state.Get();
}

bool D3D11Backend::EnsurePass(Pass p) {
    if (pass_ps_[size_t(p)]) return true;
    static const char* const kEntries[] = {"resolve", "resolve", "resolve", "blit", "clear_depth"};
    bool ms = p == Pass::ResolveMs;
    std::string defs = std::string("#define MS ") + (ms ? "1" : "0") + "\n#define FILTER " +
                       (p == Pass::ResolveFilter ? "1" : "0") + "\n";
    std::vector<uint8_t> code;
    if (!pass_vs_) {
        if (!CompileHlsl(defs + "#define vs main\n" + kPassHlsl, L"vs_5_0", code, ShaderTarget::Dxbc)) return false;
        if (FAILED(dev_->CreateVertexShader(code.data(), code.size(), nullptr, &pass_vs_))) return false;
    }
    std::string ps = defs + "#define " + kEntries[size_t(p)] + " main\n" + kPassHlsl;
    if (!CompileHlsl(ps, L"ps_5_0", code, ShaderTarget::Dxbc)) return false;
    return SUCCEEDED(dev_->CreatePixelShader(code.data(), code.size(), nullptr, &pass_ps_[size_t(p)]));
}

void D3D11Backend::SetPass(Pass p, ID3D11ShaderResourceView* src, const PassConstants& c, const D3D11_VIEWPORT& vp,
                           const RECT& scissor, const GammaRamp* ramp) {
    uint32_t bytes = sizeof(c) + (ramp ? sizeof(ramp->entries) : 0);
    Reserve(consts_, kDrawConsts);
    Alloc a = Upload(consts_, bytes, kCbAlign);
    if (a.cpu) {
        std::memcpy(a.cpu, &c, sizeof(c));
        if (ramp) std::memcpy(a.cpu + sizeof(c), ramp->entries, sizeof(ramp->entries));
    }
    Unmap();
    UINT first = a.offset / 16;
    UINT count = (bytes + kCbAlign - 1) / kCbAlign * kCbAlign / 16;
    ctx_->VSSetConstantBuffers1(0, 1, consts_.buffer.GetAddressOf(), &first, &count);
    ctx_->PSSetConstantBuffers1(0, 1, consts_.buffer.GetAddressOf(), &first, &count);
    ctx_->VSSetShader(pass_vs_.Get(), nullptr, 0);
    ctx_->PSSetShader(pass_ps_[size_t(p)].Get(), nullptr, 0);
    ctx_->PSSetShaderResources(0, 1, &src);
    ctx_->PSSetSamplers(0, 1, linear_.GetAddressOf());
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ctx_->RSSetState(pass_raster_.Get());
    ctx_->RSSetViewports(1, &vp);
    ctx_->RSSetScissorRects(1, &scissor);
}

void D3D11Backend::RunPass(Pass p, ID3D11RenderTargetView* rtv, ID3D11ShaderResourceView* src,
                           const PassConstants& c, const D3D11_VIEWPORT& vp, const RECT& scissor,
                           const GammaRamp* ramp) {
    if (!EnsurePass(p)) return;
    // target first: a bound source would be dropped
    ctx_->OMSetRenderTargets(1, &rtv, nullptr);
    SetPass(p, src, c, vp, scissor, ramp);
    ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
    ctx_->OMSetDepthStencilState(pass_depth_[0].Get(), 0);
    ctx_->Draw(4, 0);
    ID3D11ShaderResourceView* none = nullptr;
    ctx_->PSSetShaderResources(0, 1, &none);
    Unbind();
}


Resolved* D3D11Backend::FindResolved(const xenos::TextureFetch& t, const TextureBinding& b) {
    auto resolved = resolved_.find(ResolvedKey(t.base, 0));
    if (resolved == resolved_.end()) return nullptr;
    // BC fetch never reads a resolve: address reused
    bool blocks = xenos::Info(t.format).block > 1 && resolved->second.copied != int32_t(t.format);
    bool cube = b.dimension == uint8_t(xenos::Dimension::Cube);
    bool fits = resolved->second.faces > 1 ? cube : b.dimension <= 1 || FlatFetch(b, t);
    return fits && !blocks ? &resolved->second : nullptr;
}

ID3D11ShaderResourceView* D3D11Backend::TextureView(const TextureBinding& b, const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    if (Resolved* r = FindResolved(t, b)) return r->srv.Get();
    Texture* tex = FrameTexture(fetch, t);
    if (tex && tex->swap) tex = tex->swap;
    if (!tex) return nullptr;
    bool flat = FlatFetch(b, t);
    uint32_t dim = flat ? uint32_t(xenos::Dimension::D2) : b.dimension;
    if (DeepFetch(b, t)) dim = uint32_t(xenos::Dimension::D3);
    bool fits = (dim != 3 || tex->cube) && (dim != 2 || t.dimension == xenos::Dimension::D3 || flat);
    if (!fits) return nullptr;
    uint32_t kind = dim == 3 ? 2 : (dim == 2 ? 1 : 0);
    ComPtr<ID3D11ShaderResourceView>& view = tex->views[kind];
    if (view) return view.Get();
    D3D11_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = tex->format;
    if (kind == 1) {
        v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
        v.Texture3D.MipLevels = tex->levels;
    } else if (kind == 2) {
        v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
        v.TextureCube.MipLevels = tex->levels;
    } else {
        v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        v.Texture2D.MipLevels = tex->levels;
    }
    if (FAILED(dev_->CreateShaderResourceView(tex->res.Get(), &v, &view))) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D11: a texture view of dimension %u could not be made", dim);
    }
    return view.Get();
}

Texture* D3D11Backend::EnsureTexture(const xenos::TextureFetch& t) {
    tex_epoch_++;
    if (!t.base || xenos::Info(t.format).convert == xenos::Convert::Unsupported) return nullptr;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    if (levels.empty()) return nullptr;
    uint64_t key = Hash64(&levels[0], levels.size() * sizeof(xenos::Level),
                          uint64_t(t.format) | uint64_t(t.dimension) << 8 | uint64_t(t.depth) << 16 |
                              uint64_t(HostTextureFormat(t)) << 32);
    Texture& tex = textures_[key];
    if (!tex.res) {
        tex.format = HostTextureFormat(t);
        tex.levels = uint32_t(levels.size());
        tex.cube = t.dimension == xenos::Dimension::Cube;
        // BC textures are whole blocks on the host
        uint32_t block = xenos::Info(t.format).host_block;
        uint32_t w = (t.width + block - 1) / block * block;
        uint32_t h = (t.height + block - 1) / block * block;
        HRESULT hr = E_FAIL;
        if (t.dimension == xenos::Dimension::D3) {
            D3D11_TEXTURE3D_DESC d{w, h, std::max(t.depth, 1u), tex.levels, tex.format, D3D11_USAGE_DEFAULT,
                                   D3D11_BIND_SHADER_RESOURCE, 0, 0};
            ComPtr<ID3D11Texture3D> volume;
            hr = dev_->CreateTexture3D(&d, nullptr, &volume);
            tex.res = volume;
        } else {
            D3D11_TEXTURE2D_DESC d{w, h, tex.levels, std::max(t.depth, 1u), tex.format, {1, 0}, D3D11_USAGE_DEFAULT,
                                   D3D11_BIND_SHADER_RESOURCE, 0, tex.cube ? D3D11_RESOURCE_MISC_TEXTURECUBE : 0u};
            ComPtr<ID3D11Texture2D> flat;
            hr = dev_->CreateTexture2D(&d, nullptr, &flat);
            tex.res = flat;
        }
        if (FAILED(hr)) {
            textures_.erase(key);
            return nullptr;
        }
        tex.checked = ~0ull;
        tex.guest = t;
        tex.guest_levels = levels;
    }
    if (tex.checked != presents_) {
        tex.checked = presents_;
        if (!Unwritten(tex)) CheckBytes(tex, t, levels);
    }
    if (tex.pack_gen != texturedumper::Generation()) LatchPackKey(tex, t);
    if (tex.pack_key) LatchPackImage(tex);
    return &tex;
}

void D3D11Backend::LatchPackKey(Texture& tex, const xenos::TextureFetch& t) {
    tex.pack_gen = texturedumper::Generation();
    tex.swap = nullptr;
    tex.pack_key = 0;
    if (!texturedumper::Covers(t, tex.format)) return;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    texturedumper::Image img{tex.format, t.width, t.height, std::vector<texturedumper::Level>(1)};
    xenos::LoadLevel(Guest(0), t, levels[0], 0, img.levels[0].px, img.levels[0].pitch);
    uint64_t key = texturedumper::Key(t, img.levels[0]);
    if (texturedumper::WantsDump(key)) {
        img.levels.resize(levels.size());
        for (size_t l = 1; l < levels.size(); l++) {
            xenos::LoadLevel(Guest(0), t, levels[l], 0, img.levels[l].px, img.levels[l].pitch);
        }
        texturedumper::Dump(key, std::move(img));
    }
    // dumping alone keys the bytes too
    if (texturedumper::Replacing()) tex.pack_key = key;
}

// textures with the same bytes share one
void D3D11Backend::LatchPackImage(Texture& tex) {
    auto it = pack_textures_.find(tex.pack_key);
    if (it == pack_textures_.end()) {
        texturedumper::Image img;
        texturedumper::Lookup got = texturedumper::Take(tex.pack_key, img);
        if (got == texturedumper::Lookup::Loading) return;
        if (got == texturedumper::Lookup::None) {
            tex.pack_key = 0;
            return;
        }
        it = pack_textures_.try_emplace(tex.pack_key).first;
        CreatePackTexture(it->second, img);
    }
    if (it->second.res) tex.swap = &it->second;
    tex.pack_key = 0;
}

void D3D11Backend::CreatePackTexture(Texture& r, const texturedumper::Image& img) {
    r.format = img.format;
    r.levels = uint32_t(img.levels.size());
    std::vector<D3D11_SUBRESOURCE_DATA> data(r.levels);
    for (uint32_t l = 0; l < r.levels; l++) data[l] = {img.levels[l].px.data(), img.levels[l].pitch, 0};
    D3D11_TEXTURE2D_DESC d{img.width, img.height, r.levels, 1, r.format, {1, 0}, D3D11_USAGE_DEFAULT,
                           D3D11_BIND_SHADER_RESOURCE, 0, 0};
    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(dev_->CreateTexture2D(&d, data.data(), &tex))) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    r.res = tex;
}

// pack changed: images made again when drawn
void D3D11Backend::ReleasePackTextures() {
    pack_textures_.clear();
    Unbind();
}

// rehashed and uploaded on change
void D3D11Backend::CheckBytes(Texture& tex, const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels) {
    bool watching = false;
    if (tex.stable >= kWatchAfter) {
        watching = WatchPages(tex);
        if (!watching) tex.stable = 0;
    }
    uint64_t h = !watching && tex.hashed_for == presents_ ? NextHash(tex) : GuestHash(t, levels);
    if (h == tex.hash) {
        tex.stable++;
        return;
    }
    tex.hash = h;
    tex.stable = 0;
    UploadTexture(tex, t);
    tex.pack_gen = 0;
}

void TakeHash(Texture& tex) {
    uint32_t waiting = kHashWaiting;
    if (!tex.next_state.compare_exchange_strong(waiting, kHashTaken)) return;
    tex.next_hash = GuestHash(tex.guest, tex.guest_levels);
    tex.next_state.store(kHashDone, std::memory_order_release);
}

uint64_t D3D11Backend::NextHash(Texture& tex) {
    TakeHash(tex);
    while (tex.next_state.load(std::memory_order_acquire) != kHashDone) std::this_thread::yield();
    return tex.next_hash;
}

// hashed for the next frame on pool threads
void D3D11Backend::HashAhead() {
    pool_.Wait();
    hash_ahead_.clear();
    for (auto& [fetch, tex] : frame_textures_) {
        if (!tex || tex->hashed_for == presents_ || Unwritten(*tex)) continue;
        tex->hashed_for = presents_;
        tex->next_state.store(kHashWaiting, std::memory_order_relaxed);
        hash_ahead_.push_back(tex);
    }
    pool_.Start(hash_ahead_.size(), hash_job_);
}

Texture* D3D11Backend::FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::array<uint32_t, 6> key;
    std::copy(fetch, fetch + 6, key.begin());
    auto [it, added] = frame_textures_.try_emplace(key, nullptr);
    if (added) it->second = EnsureTexture(t);
    return it->second;
}

void D3D11Backend::UploadTexture(Texture& tex, const xenos::TextureFetch& t) {
    std::vector<xenos::Level> levels = xenos::Levels(t);
    bool volume = t.dimension == xenos::Dimension::D3;
    uint32_t faces = volume ? 1 : std::max(t.depth, 1u);
    std::vector<uint8_t> rows;
    std::vector<uint8_t> planes;
    g_perf.tex_uploads++;
    const uint8_t* memory = Guest(0);
    for (uint32_t face = 0; face < faces; face++) {
        for (uint32_t l = 0; l < levels.size(); l++) {
            uint32_t sub = D3D11CalcSubresource(l, face, tex.levels);
            uint32_t pitch = 0;
            if (!volume) {
                xenos::LoadLevel(memory, t, levels[l], face, rows, pitch);
                ctx_->UpdateSubresource(tex.res.Get(), sub, nullptr, rows.data(), pitch, 0);
                g_perf.tex_bytes += rows.size();
                continue;
            }
            uint32_t depth = std::max(t.depth >> l, 1u);
            planes.clear();
            size_t plane = 0;
            for (uint32_t z = 0; z < depth; z++) {
                xenos::LoadLevel(memory, t, levels[l], z, rows, pitch);
                plane = rows.size();
                planes.insert(planes.end(), rows.begin(), rows.end());
            }
            ctx_->UpdateSubresource(tex.res.Get(), sub, nullptr, planes.data(), pitch, UINT(plane));
            g_perf.tex_bytes += planes.size();
        }
    }
}

// instruction filters override the fetch constant's
ID3D11SamplerState* D3D11Backend::Sampler(const TextureBinding& b, const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    uint32_t mag = b.mag != kFilterFromFetch ? b.mag : t.mag_filter;
    uint32_t min = b.min != kFilterFromFetch ? b.min : t.min_filter;
    uint32_t mip = b.mip != kFilterFromFetch ? b.mip : t.mip_filter;
    if (Stretched(t)) min = mag = 1;
    // linear mipped only: depth maps and resolves keep theirs
    bool mipped = t.mip_base && t.mip_max && mip != 2;
    // 0 off, else 2-16
    uint32_t level = std::min<uint32_t>(std::bit_width(std::max(app::Get().aniso, 1u)), 5);
    uint32_t aniso = (min & 1) && mipped ? level : 0;
    D3D11_SAMPLER_DESC d{};
    if (aniso > 1) {
        d.Filter = D3D11_FILTER_ANISOTROPIC;
        d.MaxAnisotropy = 1u << (aniso - 1);
    } else {
        d.Filter = D3D11_ENCODE_BASIC_FILTER(min & 1 ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT,
                                             mag & 1 ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT,
                                             mip == 1 ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT, false);
    }
    d.AddressU = AddressMode(t.clamp[0]);
    d.AddressV = AddressMode(t.clamp[1]);
    d.AddressW = AddressMode(t.clamp[2]);
    // black, white, two YCbCr blacks
    static constexpr float kBorders[4][4] = {{0, 0, 0, 0}, {1, 1, 1, 1}, {0.5f, 0, 0.5f, 0}, {0, 0.5f, 0.5f, 0}};
    const float(&border)[4] = kBorders[fetch[5] & 3];
    std::copy(std::begin(border), std::end(border), d.BorderColor);
    d.MipLODBias = t.lod_bias / 32.0f;
    d.MinLOD = float(t.mip_min);
    // base map filter samples mip_min alone
    d.MaxLOD = mip == 2 ? float(t.mip_min) + 0.25f : float(t.mip_max);
    auto& state = samplers_[Hash64(&d, sizeof(d))];
    if (!state) dev_->CreateSamplerState(&d, &state);
    return state.Get();
}

void D3D11Backend::FetchOptions(const State& s, const ShaderInfo& info, uint32_t side, ShaderOptions& o) {
    FetchOpts& c = fetch_opts_[side];
    uint32_t n = std::min<uint32_t>(uint32_t(info.textures.size()), 32);
    uint32_t fetch[32][6];
    for (uint32_t i = 0; i < n; i++) ReadFetch(s, info.textures[i].fetch, fetch[i]);
    if (c.info != &info || std::memcmp(c.fetch, fetch, n * sizeof(fetch[0])) != 0) {
        c.info = &info;
        std::memcpy(c.fetch, fetch, n * sizeof(fetch[0]));
        std::fill(std::begin(c.flat), std::end(c.flat), false);
        std::fill(std::begin(c.deep), std::end(c.deep), false);
        std::fill(std::begin(c.exp_adjust), std::end(c.exp_adjust), int8_t(0));
        std::fill(std::begin(c.exp_mask), std::end(c.exp_mask), uint8_t(0));
        FlatFetches(s, info, c.flat, c.deep);
        ExpAdjusts(s, info, c.exp_adjust, c.exp_mask);
    }
    std::copy(std::begin(c.flat), std::end(c.flat), o.flat);
    std::copy(std::begin(c.deep), std::end(c.deep), o.deep);
    std::copy(std::begin(c.exp_adjust), std::end(c.exp_adjust), o.exp_adjust);
    std::copy(std::begin(c.exp_mask), std::end(c.exp_mask), o.exp_mask);
}

// textures sharing a sampler slot take the first
void D3D11Backend::BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots) {
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    ID3D11ShaderResourceView* views[kPsTextures] = {};
    ID3D11SamplerState* samplers[kDxbcSamplers] = {};
    uint32_t swizzles[kPsTextures] = {};
    for (uint32_t i = 0; i < used; i++) {
        const TextureBinding& b = info.textures[i];
        uint32_t fetch[6];
        ReadFetch(s, b.fetch, fetch);
        uint32_t slot = i < info.sampler_slots.size() ? info.sampler_slots[i] : i;
        TexSlot& kept = tex_slots_[side][i];
        if (kept.binding == &b && kept.epoch == tex_epoch_ && std::memcmp(kept.fetch, fetch, sizeof(fetch)) == 0) {
            views[i] = kept.view;
            swizzles[i] = kept.swizzle;
            if (slot < kDxbcSamplers && !samplers[slot]) samplers[slot] = kept.sampler;
            continue;
        }
        views[i] = TextureView(b, fetch);
        swizzles[i] = Swizzle(xenos::DecodeTextureFetch(fetch));
        ID3D11SamplerState* sampler = Sampler(b, fetch);
        if (slot < kDxbcSamplers && !samplers[slot]) samplers[slot] = sampler;
        kept.binding = &b;
        std::copy(fetch, fetch + 6, kept.fetch);
        kept.epoch = tex_epoch_;
        kept.view = views[i];
        kept.sampler = sampler;
        kept.swizzle = swizzles[i];
    }
    Binds& last = binds_;
    if (!last.valid || std::memcmp(last.views[side], views, sizeof(views)) != 0) {
        std::memcpy(last.views[side], views, sizeof(views));
        if (side == 0) {
            ctx_->VSSetShaderResources(0, kVsTextures, views);
        } else {
            ctx_->PSSetShaderResources(0, kPsTextures, views);
        }
    }
    if (!last.valid || std::memcmp(last.samplers[side], samplers, sizeof(samplers)) != 0) {
        std::memcpy(last.samplers[side], samplers, sizeof(samplers));
        if (side == 0) {
            ctx_->VSSetSamplers(0, kDxbcSamplers, samplers);
        } else {
            ctx_->PSSetSamplers(0, kDxbcSamplers, samplers);
        }
    }
    // a ring discard loses the bound bytes
    BindBuffer(side == 0 ? 1 : 2, kCbSwizzles, swizzles, sizeof(swizzles));
}


// recorded for the pipeline renderers
void D3D11Backend::RecordRecipe(const State& s, const ShaderOptions& vs_opt, const ShaderOptions* ps_opt,
                                const StateKey& k, const Bound& b, D3D_PRIMITIVE_TOPOLOGY topo, const Variant* vsv,
                                const Variant* psv) {
    RecipeState r;
    std::copy(std::begin(k.blend), std::end(k.blend), r.blend);
    r.color_mask = k.color_mask;
    r.color_control = k.color_control;
    r.depth_control = k.depth_control;
    r.stencil = k.stencil;
    r.su_mode = k.su_mode;
    r.poly_offset[0] = k.poly_offset[0];
    r.poly_offset[1] = k.poly_offset[1];
    std::copy(std::begin(b.colors), std::end(b.colors), r.colors);
    r.depth = b.ds != nullptr;
    r.samples = b.rt ? b.rt->samples : b.ds->samples;
    r.topology = topo == D3D_PRIMITIVE_TOPOLOGY_POINTLIST                                        ? 1
                 : topo == D3D_PRIMITIVE_TOPOLOGY_LINELIST || topo == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP ? 2
                                                                                                    : 3;
    bool strip = topo == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP || topo == D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
    r.strip_cut = strip && Bits(s.Reg(kPaSuScModeCntl), 21, 1);
    r.flags = kRecipePipeline;
    if (last_recipe_.vs == vsv && last_recipe_.ps == psv && std::memcmp(&last_recipe_.r, &r, sizeof(r)) == 0) return;
    last_recipe_ = {r, vsv, psv};
    uint64_t key = Hash64(&r, sizeof(r), s.vs->hash ^ (s.ps ? s.ps->hash * 31 : 0));
    key = Hash64(&vs_opt, sizeof(vs_opt), key);
    if (ps_opt) key = Hash64(ps_opt, sizeof(*ps_opt), key);
    if (!recipes_seen_.insert(key).second) return;
    Recipes::Shared().Record(s.vs, vs_opt, s.ps, ps_opt, r);
}

void D3D11Backend::FillKeyStates(const State& s, float scale, StateKey& k) const {
    for (uint32_t i = 0; i < 4; i++) k.blend[i] = s.Reg(i == 0 ? kRbBlendControl0 : kRbBlendControl1 + i - 1);
    k.color_mask = s.Reg(kRbColorMask);
    k.color_control = s.Reg(kRbColorControl) & 0x10;
    k.depth_control = PipelineDepthControl(s.Reg(kRbDepthControl));
    uint32_t sr = s.Reg(kRbStencilRefMask);
    if (Bits(k.depth_control, 0, 1)) k.stencil = Bits(sr, 8, 8) | Bits(sr, 16, 8) << 8;
    k.su_mode = s.Reg(kPaSuScModeCntl) & 0x9FFF;
    if (Bits(k.su_mode, 11, 2)) {
        // console slope per 1/16 guest pixel, host per host pixel
        k.poly_offset[0] = s.RegF(kPaSuPolyOffsetFrontScale) / 16 * scale;
        k.poly_offset[1] = s.RegF(kPaSuPolyOffsetFrontScale + 1);
    }
}

bool D3D11Backend::BindTargets(const State& s, const ShaderInfo& ps, StateKey& k, Bound& b) {
    uint32_t height = TargetHeight(s);
    ID3D11RenderTargetView* rtv[4] = {};
    uint32_t count = 0;
    b = {TargetWidth(s), height, scale_};
    bool tested = DepthTested(s.Reg(kRbDepthControl));
    for (uint32_t i = 0; i < 4; i++) {
        if (!(ps.exports >> i & 1) || !Bits(s.Reg(kRbColorMask), 4 * i, 4)) continue;
        Target* t = ColorTarget(s, i, height, tested);
        if (!t) continue;
        ApplySpanClear(*t);
        if (!b.rt) b.rt = t;
        b.colors[i] = t->fmt;
        rtv[i] = t->rtv.Get();
        count = i + 1;
    }
    Target* ds = nullptr;
    if (Bits(s.Reg(kRbDepthControl), 0, 3)) {
        ds = DepthTarget(s, height, scale_ < 1 && b.rt && b.rt->scale == 1);
        if (ds) ApplySpanClear(*ds);
    }
    if (!count && !ds) return false;
    b.ds = ds;
    b.scale = b.rt ? b.rt->scale : ds->scale;
    drawn_scale_ = b.scale;
    ID3D11DepthStencilView* dsv = ds ? ds->dsv.Get() : nullptr;
    bool views = Latch(binds_.rtv, rtv);
    if (Latch(binds_.dsv, dsv) || views) ctx_->OMSetRenderTargets(4, rtv, dsv);
    return true;
}

// byte order fixed
bool D3D11Backend::UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max) {
    uint32_t format = uint32_t(a.index32) | a.index_endian << 1;
    KeptIndices& kept = kept_indices_[KeptSlot(a.indices, a.count, format)];
    bool range = kept.data == a.indices && kept.count == a.count && kept.format == format;
    bool same = range && kept.epoch == upload_epoch_;
    bool held = !same && range && kept.watch.ring == data_.epoch && KeptUnwritten(kept.watch);
    uint32_t offset = kept.offset;
    if (a.fenced && (same || held)) {
        if (held) kept.watch.rewrites = 0;
        min = kept.min;
        max = kept.max;
    } else {
        Alloc ib = Upload(data_, a.count * 4, 4);
        if (!ib.cpu) return false;
        uint32_t rewrites = range ? kept.watch.rewrites : 0;
        KeptWatch watch;
        watch.rewrites = rewrites;
        watch.ring = data_.epoch;
        if (a.fenced) WatchKept(watch, a.indices, uint64_t(a.count) * (a.index32 ? 4 : 2));
        auto* out = reinterpret_cast<uint32_t*>(ib.cpu);
        xenos::Endian e = xenos::Endian(a.index_endian);
        bool swap16 = e == xenos::Endian::Swap8In16;  // only 8in16 stays within a 16-bit index
        IndexRange r = a.index32 ? CopyIndices32(a.indices, a.count, e, out)
                                 : CopyIndices16(a.indices, a.count, swap16, out);
        if (r.min > r.max) return false;
        min = r.min;
        max = r.max;
        offset = ib.offset;
        if (a.fenced) kept = {a.indices, a.count, format, upload_epoch_, offset, min, max, watch};
    }
    if (Latch(binds_.index_offset, offset)) ctx_->IASetIndexBuffer(data_.buffer.Get(), DXGI_FORMAT_R32_UINT, offset);
    return true;
}

// fans, quads and loops made lists
bool D3D11Backend::UploadIndices(const DrawArgs& a, D3D_PRIMITIVE_TOPOLOGY& topo, uint32_t& count, uint32_t& min,
                                 uint32_t& max) {
    count = a.count;
    if (a.indices && DirectTopology(a.prim, topo)) return count && UploadDirectIndices(a, min, max);
    std::vector<uint32_t>& src = index_src_;
    src.resize(a.count);
    if (a.indices && a.index32) {
        std::memcpy(src.data(), a.indices, size_t(a.count) * 4);
        xenos::SwapEndian(reinterpret_cast<uint8_t*>(src.data()), size_t(a.count) * 4, xenos::Endian(a.index_endian));
    } else if (a.indices) {
        // only 8in16 stays within a 16-bit index
        bool swap = xenos::Endian(a.index_endian) == xenos::Endian::Swap8In16;
        for (uint32_t i = 0; i < a.count; i++) {
            uint16_t v;
            std::memcpy(&v, a.indices + i * 2, 2);
            if (swap) v = __builtin_bswap16(v);
            src[i] = v == 0xFFFF ? 0xFFFFFFFF : v;
        }
    } else {
        for (uint32_t i = 0; i < a.count; i++) src[i] = a.start + i;
    }
    std::vector<uint32_t>& out = index_out_;
    out.clear();
    switch (a.prim) {
        case kPrimPointList: topo = D3D_PRIMITIVE_TOPOLOGY_POINTLIST; break;
        case kPrimLineList: topo = D3D_PRIMITIVE_TOPOLOGY_LINELIST; break;
        case kPrimLineStrip: topo = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP; break;
        case kPrimTriangleStrip: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP; break;
        case kPrimLineLoop:
            topo = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
            if (!src.empty()) src.push_back(src[0]);
            break;
        case kPrimTriangleFan:
            topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
            for (uint32_t i = 1; i + 1 < src.size(); i++) out.insert(out.end(), {src[0], src[i], src[i + 1]});
            break;
        case kPrimQuadList:
            topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
            for (uint32_t i = 0; i + 3 < src.size(); i += 4) {
                out.insert(out.end(), {src[i], src[i + 1], src[i + 2], src[i], src[i + 2], src[i + 3]});
            }
            break;
        case kPrimTriangleList: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST; break;
        default:
            static bool logged = false;
            if (!std::exchange(logged, true)) LOGR("D3D11: primitive type %u left out", a.prim);
            return false;
    }
    const std::vector<uint32_t>& list = out.empty() ? src : out;
    count = uint32_t(list.size());
    if (!count) return false;
    min = UINT32_MAX;
    max = 0;
    for (uint32_t v : list) {
        if (v == 0xFFFF || v == 0xFFFFFFFF) continue;
        min = std::min(min, v);
        max = std::max(max, v);
    }
    if (min > max) return false;
    Alloc ib = Upload(data_, uint32_t(list.size() * 4), 4);
    if (!ib.cpu) return false;
    std::memcpy(ib.cpu, list.data(), list.size() * 4);
    if (Latch(binds_.index_offset, ib.offset)) {
        ctx_->IASetIndexBuffer(data_.buffer.Get(), DXGI_FORMAT_R32_UINT, ib.offset);
    }
    return true;
}

// raw: the vertex shader decodes them
void D3D11Backend::UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max) {
    std::vector<VertexFetchConstant>& fetch = stream_consts_;
    fetch.assign(std::max<size_t>(vs.fetches.size(), 1), {});
    auto& copied = stream_copies_;
    copied.clear();
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        VertexFetchConstant c = sf.fetch;
        c.format |= sf.endian << 8;
        uint32_t stride = std::max(c.stride, 4u);
        auto key = std::make_pair(sf.data, stride);
        auto it = std::find_if(copied.begin(), copied.end(), [&](const auto& c) { return c.first == key; });
        if (it == copied.end()) {
            // computed indices may read any vertex
            int64_t low = vs.fetch_anywhere ? 0 : std::max<int64_t>(int64_t(min) + a.base_vertex, 0);
            int64_t high = vs.fetch_anywhere ? UINT32_MAX : std::max<int64_t>(int64_t(max) + a.base_vertex + 1, 0);
            uint64_t first = std::max<uint64_t>(uint64_t(low) * stride, sf.first);
            uint64_t end = std::min<uint64_t>(uint64_t(high) * stride, sf.size);
            uint64_t bytes = end > first ? end - first : 0;
            KeptVertices& kept = kept_vertices_[KeptSlot(sf.data, first, end)];
            bool range = kept.data == sf.data && kept.first == first && kept.end == end;
            bool same = range && kept.epoch == upload_epoch_;
            bool held = !same && range && kept.watch.ring == data_.epoch && KeptUnwritten(kept.watch);
            if (a.fenced && (same || held)) {
                if (held) kept.watch.rewrites = 0;
                copied.emplace_back(key, uint32_t(kept.offset - first));
            } else {
                Alloc v = Upload(data_, uint32_t(std::max<uint64_t>(bytes, 16)), 16);
                if (a.fenced) {
                    uint32_t rewrites = range ? kept.watch.rewrites : 0;
                    kept = {sf.data, first, end, upload_epoch_, v.offset};
                    kept.watch.rewrites = rewrites;
                    kept.watch.ring = data_.epoch;
                    WatchKept(kept.watch, sf.data + (first - sf.first), bytes);
                }
                if (bytes && v.cpu) std::memcpy(v.cpu, sf.data + (first - sf.first), size_t(bytes));
                copied.emplace_back(key, uint32_t(v.offset - first));
            }
            it = copied.end() - 1;
        }
        c.address += it->second;
        fetch[k] = c;
    }
    BindBuffer(1, kCbFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
}

void D3D11Backend::SetConstantBuffer(ShaderStage stage, uint32_t slot, uint32_t offset, uint32_t size) {
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint32_t now[2] = {offset, size};
    if (!Latch(binds_.cb[side][slot], now)) return;
    UINT first = offset / 16;
    UINT count = size / 16;
    if (side == 0) {
        ctx_->VSSetConstantBuffers1(slot, 1, consts_.buffer.GetAddressOf(), &first, &count);
    } else {
        ctx_->PSSetConstantBuffers1(slot, 1, consts_.buffer.GetAddressOf(), &first, &count);
    }
}

void D3D11Backend::BindBuffer(uint32_t stages, uint32_t slot, const void* data, uint32_t size) {
    Held& h = held_[slot][stages == 2 ? 1 : 0];
    bool same = h.epoch == consts_.epoch && h.bytes.size() == size && std::memcmp(h.bytes.data(), data, size) == 0;
    if (!same) {
        Alloc a = Upload(consts_, size, kCbAlign);
        if (a.cpu) std::memcpy(a.cpu, data, size);
        auto* p = static_cast<const uint8_t*>(data);
        h.bytes.assign(p, p + size);
        h.offset = a.offset;
        h.epoch = consts_.epoch;
    }
    uint32_t bytes = (size + kCbAlign - 1) / kCbAlign * kCbAlign;
    if (stages & 1) SetConstantBuffer(ShaderStage::Vertex, slot, h.offset, bytes);
    if (stages & 2) SetConstantBuffer(ShaderStage::Pixel, slot, h.offset, bytes);
}

// only the blocks the shader reads, swapped
void D3D11Backend::BindFloats(ShaderStage stage, const uint8_t* be, const uint64_t (&read)[2]) {
    constexpr uint32_t kBlock = 32;
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint64_t(&held)[2] = const_held_[side];
    bool same = const_size_[side] && const_epoch_[side] == consts_.epoch && !(read[0] & ~held[0]) &&
                !(read[1] & ~held[1]);
    for (uint32_t w = 0; w < 2 && same; w++) {
        for (uint64_t m = read[w]; m && same; m &= m - 1) {
            uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
            same = std::memcmp(const_last_[side] + at, be + at, kBlock) == 0;
        }
    }
    if (!same) {
        uint32_t hi = 0;
        if (read[0] | read[1]) hi = read[1] ? 128 - std::countl_zero(read[1]) : 64 - std::countl_zero(read[0]);
        uint32_t end = std::max(hi * kBlock, kBlock);
        Alloc a = Upload(consts_, end, kCbAlign);
        for (uint32_t w = 0; w < 2 && a.cpu; w++) {
            for (uint64_t m = read[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                for (uint32_t i = 0; i < kBlock; i += 4) {
                    uint32_t v = Be32(be + at + i);
                    std::memcpy(a.cpu + at + i, &v, 4);
                }
                std::memcpy(const_last_[side] + at, be + at, kBlock);
            }
        }
        held[0] = read[0];
        held[1] = read[1];
        const_offset_[side] = a.offset;
        const_size_[side] = (end + kCbAlign - 1) / kCbAlign * kCbAlign;
        const_epoch_[side] = consts_.epoch;
    }
    SetConstantBuffer(stage, kCbFloats, const_offset_[side], const_size_[side]);
}

// constants come big endian: swapped on upload
void D3D11Backend::BindConstants(const State& s, const DrawConstants& c) {
    static const uint64_t kNone[2] = {};
    BindFloats(ShaderStage::Vertex, s.consts, s.vs->info.constants);
    BindFloats(ShaderStage::Pixel, s.consts + kConstBytes, s.ps ? s.ps->info.constants : kNone);
    uint32_t flow[sizeof(FlowConstants) / 4];
    for (uint32_t i = 0; i < 8; i++) flow[i] = Be32(s.bools + i * 4);
    for (uint32_t i = 0; i < 32; i++) flow[8 + i] = Be32(s.loops + i * 4);
    BindBuffer(3, kCbFlow, flow, sizeof(flow));
    BindBuffer(3, kCbDraw, &c, sizeof(c));
}

void D3D11Backend::Unbind() {
    binds_ = {};
    tex_epoch_++;
}

void D3D11Backend::Draw(const State& s, const DrawArgs& a) {
    if (!s.vs || !s.consts || !s.fetch || !a.count) return;
    if (Bits(s.Reg(kPaSuScModeCntl), 0, 2) == 3) return;
    ShaderOptions vs_opt;
    std::copy(std::begin(s.link.export_map), std::end(s.link.export_map), vs_opt.export_map);
    ShaderOptions ps_opt;
    ps_opt.vpos_reg = s.link.vpos_reg;
    ps_opt.alpha_test = Bits(s.Reg(kRbColorControl), 3, 1) && Bits(s.Reg(kRbColorControl), 0, 3) != 7;
    FetchOptions(s, s.vs->info, 0, vs_opt);
    if (s.ps) FetchOptions(s, s.ps->info, 1, ps_opt);
    RuntimeOptions runtime;
    runtime.Take(vs_opt, s.ps ? &ps_opt : nullptr);
    Variant* vs = EnsureVariant(s.vs, vs_opt);
    // depth only draw
    Variant* ps = s.ps ? EnsureVariant(s.ps, ps_opt) : nullptr;
    if (!vs || (s.ps && !ps) || (!vs->info.fetches.empty() && !a.streams)) return;
    ID3D11VertexShader* vso = VertexShader(*vs);
    ID3D11PixelShader* pso = ps ? PixelShader(*ps) : nullptr;
    if (!vso || (ps && !pso)) return;
    static const ShaderInfo kNoPixelShader;
    const ShaderInfo& ps_info = ps ? ps->info : kNoPixelShader;

    StateKey k;
    Bound bound;
    if (!BindTargets(s, ps_info, k, bound)) return;
    if (cap_ && bound.rt && CapStep(bound.rt)) BindTargets(s, ps_info, k, bound);
    FillKeyStates(s, bound.scale, k);
    if (!bound.ds) k.depth_control = 0;
    Reserve(data_, kDrawData);
    Reserve(consts_, kDrawConsts);
    if (a.fences != draw_fences_) {
        draw_fences_ = a.fences;
        upload_epoch_++;
    }
    D3D_PRIMITIVE_TOPOLOGY topo;
    uint32_t count = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    if (!UploadIndices(a, topo, count, min, max)) return;
    RecordRecipe(s, vs_opt, s.ps ? &ps_opt : nullptr, k, bound, topo, vs, ps);
    UploadStreams(a, vs->info, min, max);
    BindTextures(s, vs->info, ShaderStage::Vertex, kVsTextures);
    BindTextures(s, ps_info, ShaderStage::Pixel, kPsTextures);
    DrawConstants c{};
    FillDrawConstants(s, bound.w, bound.h, bound.scale, c);
    c.runtime = runtime;
    c.base_vertex = a.base_vertex;
    BindConstants(s, c);
    g_perf.draws++;

    float factor[4];
    for (uint32_t i = 0; i < 4; i++) factor[i] = s.RegF(kRbBlendRed + i);
    ID3D11BlendState* blend = BlendState(k);
    bool factor_changed = Latch(binds_.blend_factor, factor);
    if (Latch(binds_.blend, blend) || factor_changed) ctx_->OMSetBlendState(blend, factor, 0xFFFFFFFF);
    ID3D11DepthStencilState* depth = DepthState(k);
    uint32_t stencil_ref = Bits(s.Reg(kRbStencilRefMask), 0, 8);
    bool ref_changed = Latch(binds_.stencil_ref, stencil_ref);
    if (Latch(binds_.depth, depth) || ref_changed) ctx_->OMSetDepthStencilState(depth, stencil_ref);
    ID3D11RasterizerState* raster = RasterState(k);
    if (Latch(binds_.raster, raster)) ctx_->RSSetState(raster);
    D3D11_VIEWPORT vp{0, 0, std::ceil(bound.w * bound.scale), std::ceil(bound.h * bound.scale), 0, 1};
    RECT sc = HostRect(GuestScissor(s, bound.w, bound.h), bound.scale);
    if (Latch(binds_.viewport, vp)) ctx_->RSSetViewports(1, &vp);
    if (Latch(binds_.scissor, sc)) ctx_->RSSetScissorRects(1, &sc);
    if (Latch(binds_.vs, vso)) ctx_->VSSetShader(vso, nullptr, 0);
    if (Latch(binds_.ps, pso)) ctx_->PSSetShader(pso, nullptr, 0);
    if (Latch(binds_.topology, topo)) ctx_->IASetPrimitiveTopology(topo);
    Unmap();
    ctx_->DrawIndexed(count, 0, 0);
    binds_.valid = true;
    if (cap_) {
        uint32_t rt = bound.rt ? bound.rt->surface.base : 0;
        uint32_t ds = bound.ds ? bound.ds->surface.base : 0;
        std::fprintf(cap_, "%04u draw prim %u count %u into %ux%u rt %u ds %u vs %p ps %p\n", cap_i_++, a.prim,
                     count, bound.w, bound.h, rt, ds, static_cast<const void*>(vs), static_cast<const void*>(ps));
        CapState(cap_, s);
        CapShader(s.vs, vs_opt, vs);
        if (s.ps) CapShader(s.ps, ps_opt, ps);
        CapConstants(cap_, "vs", s.consts, vs->info);
        CapConstants(cap_, "ps", s.consts + kConstBytes, ps_info);
        CapStreams(cap_, a, vs->info, min, max);
        for (uint32_t i = 0; i < ps_info.textures.size(); i++) {
            uint32_t fetch[6];
            ReadFetch(s, ps_info.textures[i].fetch, fetch);
            xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
            bool resolve = FindResolved(t, ps_info.textures[i]) != nullptr;
            std::fprintf(cap_, "     tex %u at %08X format %u %ux%u%s\n", i, t.base, uint32_t(t.format), t.width,
                         t.height, resolve ? " resolve" : "");
            CapFetch(cap_, fetch, t);
        }
    }
}

// whole clears also clear targets in the same EDRAM range
void D3D11Backend::Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
                         const Rect* rect) {
    g_perf.clears++;
    uint32_t height = TargetHeight(s);
    uint32_t width = TargetWidth(s);
    Rect r = GuestScissor(s, width, height);
    if (rect) {
        r = {std::max(r.x1, rect->x1), std::max(r.y1, rect->y1), std::min(r.x2, rect->x2), std::min(r.y2, rect->y2)};
    }
    if (r.x1 >= r.x2 || r.y1 >= r.y2) return;
    bool whole = r.x1 == 0 && r.y1 == 0 && r.x2 == int32_t(width) && r.y2 == int32_t(height);
    if (cap_) {
        std::fprintf(cap_, "%04u clear flags %X colour %g %g %g %g z %g stencil %u rect %d %d %d %d\n", cap_i_++, flags,
                     color[0], color[1], color[2], color[3], z, stencil, r.x1, r.y1, r.x2, r.y2);
        CapState(cap_, s);
    }
    auto clear = [&](Target* t, uint32_t which) {
        if (!t) return;
        if (cap_ && !t->depth) CapStep(t);
        RECT host = HostRect(r, t->scale);
        ClearTarget(*t, which, color, z, uint8_t(stencil), whole ? nullptr : &host);
        if (whole) ClearSpan(*t, which, color, z, uint8_t(stencil));
    };
    for (uint32_t i = 0; i < 4; i++) {
        if (flags >> i & 1) clear(ColorTarget(s, i, height), 1u << i);
    }
    if (flags & (kClearZ | kClearStencil)) clear(DepthTarget(s, height), flags & (kClearZ | kClearStencil));
}

// held on the host, read in place of guest memory
void D3D11Backend::Resolve(const State& s, const ResolveArgs& r) {
    tex_epoch_++;
    g_perf.resolves++;
    uint32_t height = std::max<uint32_t>(TargetHeight(s), uint32_t(r.rect.y2));
    Target* src = r.source < 4 ? ColorTarget(s, r.source, height) : DepthTarget(s, height);
    if (src) ApplySpanClear(*src);
    const xenos::FormatInfo& fi = xenos::Info(xenos::TexFormat(r.dst_format));
    if (src && cap_) {
        std::fprintf(cap_, "%04u resolve %s %u to %08X format %u\n", cap_i_, src->depth ? "depth" : "colour",
                     src->surface.base, r.dst_base, r.dst_format);
        std::fprintf(cap_, "     rect %d %d %d %d at %d %d bias %d clear %X colour %g %g %g %g z %g\n", r.rect.x1,
                     r.rect.y1, r.rect.x2, r.rect.y2, r.dst_x, r.dst_y, r.exp_bias, r.clear, r.clear_color[0],
                     r.clear_color[1], r.clear_color[2], r.clear_color[3], r.clear_z);
        CapState(cap_, s);
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_resolve_%08X", cap_i_++, r.dst_base);
        CapSave(*src, name);
    }
    if (src && fi.block == 1 && fi.convert != xenos::Convert::Unsupported) {
        uint32_t w = std::max(r.dst_pitch, 1u);
        uint32_t h = std::max(r.dst_height, 1u);
        if (!src->depth && LookupResolve(w, h)) {
            const Edram& sf = src->surface;
            shrunk_.Lookup(TargetMapKey(sf.base, sf.format, sf.samples, false, src->width, 0));
        }
        float scale = ResolveScale(w, h, r.rect, src->depth, src->scale);
        Resolved& dst = EnsureResolved(ResolvedKey(r.dst_base, 0), fi.host, w, h, scale, r.dst_faces);
        dst.copied = -1;
        if (dst.tex) CopyResolve(*src, dst, r);
        auto read = cpu_reads_.find(r.dst_base);
        if (read != cpu_reads_.end()) ReadBackResolve(read->second, dst);
    } else if (src) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D11: resolve to format %u left out", r.dst_format);
    }
    // only the copied rect is cleared (tile by tile resolves)
    if (src && r.clear) {
        const Rect& c = r.rect;
        bool whole = c.x1 <= 0 && c.y1 <= 0 && c.x2 >= int32_t(TargetWidth(s)) && c.y2 >= int32_t(height);
        RECT host = HostRect(c, src->scale);
        uint8_t stencil = uint8_t(r.clear_stencil);
        ClearTarget(*src, r.clear, r.clear_color, r.clear_z, stencil, whole ? nullptr : &host);
        if (whole) ClearSpan(*src, r.clear, r.clear_color, r.clear_z, stencil);
    }
}

bool Fits(const Resolved& r, DXGI_FORMAT format, uint32_t w, uint32_t h, uint32_t faces, float scale) {
    return r.tex && r.format == format && r.width == w && r.height == h && r.faces == faces && r.scale == scale;
}

Resolved& D3D11Backend::EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                                       uint32_t faces) {
    tex_epoch_++;
    constexpr size_t kSpares = 2;
    scale = EdgeScale(scale, w, h);
    Resolved& dst = resolved_[key];
    if (Fits(dst, format, w, h, faces, scale)) return dst;
    for (auto it = spare_resolved_.find(key); it != spare_resolved_.end() && it->first == key;) {
        auto next = std::next(it);
        if (it->second.scale != scale && it->second.scale != scale_ && it->second.scale != 1) {
            DropSpare(it);
        } else if (Fits(it->second, format, w, h, faces, scale)) {
            std::swap(dst, it->second);
            return dst;
        }
        it = next;
    }
    if (dst.tex) {
        if (spare_resolved_.count(key) == kSpares) DropSpare(spare_resolved_.find(key));
        spare_resolved_.emplace(key, std::move(dst));
        dst = {};
    }
    dst.format = format;
    dst.width = w;
    dst.height = h;
    dst.faces = faces;
    dst.scale = scale;
    D3D11_TEXTURE2D_DESC d{};
    d.Width = std::max(uint32_t(std::ceil(w * scale)), 1u);
    d.Height = std::max(uint32_t(std::ceil(h * scale)), 1u);
    d.MipLevels = 1;
    d.ArraySize = faces;
    d.Format = format;
    d.SampleDesc.Count = 1;
    d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    d.MiscFlags = faces == 6 ? D3D11_RESOURCE_MISC_TEXTURECUBE : 0;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &dst.tex))) return dst;
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = format;
    if (faces == 6) {
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
        sv.TextureCube.MipLevels = 1;
    } else {
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = 1;
    }
    dev_->CreateShaderResourceView(dst.tex.Get(), &sv, &dst.srv);
    dst.rtv.resize(faces);
    for (uint32_t f = 0; f < faces; f++) {
        D3D11_RENDER_TARGET_VIEW_DESC rv{};
        rv.Format = format;
        rv.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
        rv.Texture2DArray.FirstArraySlice = f;
        rv.Texture2DArray.ArraySize = 1;
        dev_->CreateRenderTargetView(dst.tex.Get(), &rv, &dst.rtv[f]);
    }
    return dst;
}

void D3D11Backend::DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it) { spare_resolved_.erase(it); }

void D3D11Backend::DropResolved(uint32_t base) {
    std::erase_if(resolved_, [&](auto& entry) { return uint32_t(entry.first) == base; });
    std::erase_if(spare_resolved_, [&](auto& entry) { return uint32_t(entry.first) == base; });
    Unbind();
}

// D3DX copies through guest memory: kept like the resolve
void D3D11Backend::Copy(const CopyArgs& c) {
    tex_epoch_++;
    xenos::TextureFetch src = xenos::DecodeTextureFetch(c.src);
    xenos::TextureFetch dst = xenos::DecodeTextureFetch(c.dst);
    if (!dst.base) {
        LatchCpuRead(c.src);
        return;
    }
    if (dst.mip_min || src.base == dst.base) return;
    auto from = resolved_.find(ResolvedKey(src.base, 0));
    const xenos::FormatInfo& fi = xenos::Info(dst.format);
    if (src.mip_min || from == resolved_.end() || !from->second.tex || fi.convert == xenos::Convert::Unsupported) {
        DropResolved(dst.base);
        return;
    }
    // BC destination held uncompressed
    DXGI_FORMAT host = fi.block > 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : fi.host;
    Rect sr = c.src_rect;
    if (sr.x2 <= sr.x1 || sr.y2 <= sr.y1) sr = {0, 0, int32_t(src.width), int32_t(src.height)};
    Rect dr = c.dst_rect;
    if (dr.x2 <= dr.x1 || dr.y2 <= dr.y1) dr = {0, 0, int32_t(dst.width), int32_t(dst.height)};
    Resolved& out = EnsureResolved(ResolvedKey(dst.base, 0), host, dst.width, dst.height, from->second.scale);
    out.copied = int32_t(dst.format);
    if (out.tex) CopyResolved(resolved_[ResolvedKey(src.base, 0)], out, sr, dr);
}

// as D3DX's linear and box filters
void D3D11Backend::CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst) {
    if (!EnsurePass(Pass::Blit)) return;
    float w = float(from.width);
    float h = float(from.height);
    PassConstants c;
    float uv[4] = {src.x1 / w, src.y1 / h, (src.x2 - src.x1) / w, (src.y2 - src.y1) / h};
    std::copy(std::begin(uv), std::end(uv), c.rect);
    c.opts[1] = 1;
    c.opts[2] = 1;
    c.opts[3] = 1;
    float ts = to.scale;
    float dw = (dst.x2 - dst.x1) * ts;
    float dh = (dst.y2 - dst.y1) * ts;
    D3D11_VIEWPORT vp{dst.x1 * ts, dst.y1 * ts, dw, dh, 0, 1};
    RECT sc{0, 0, LONG(std::ceil(to.width * ts)), LONG(std::ceil(to.height * ts))};
    RunPass(Pass::Blit, to.rtv[0].Get(), from.srv.Get(), c, vp, sc);
}

// lock: resolves read back from now on
void D3D11Backend::LatchCpuRead(const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool same_bytes = fi.block == 1 && fi.convert == xenos::Convert::None && fi.host_bytes == fi.bytes;
    if (!t.base || t.mip_min || t.dimension != xenos::Dimension::D2 || !same_bytes) return;
    std::memcpy(cpu_reads_[t.base].fetch, fetch, sizeof(CpuRead::fetch));
}

void D3D11Backend::ReadBackResolve(CpuRead& read, Resolved& from) {
    uint32_t slot = read.next;
    xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
    if (read.pending[slot] || !from.tex || from.faces != 1 || xenos::Info(t.format).host != from.format) return;
    D3D11_TEXTURE2D_DESC d{};
    from.tex->GetDesc(&d);
    ComPtr<ID3D11Texture2D>& staging = read.staging[slot];
    D3D11_TEXTURE2D_DESC have{};
    if (staging) staging->GetDesc(&have);
    if (!staging || have.Width != d.Width || have.Height != d.Height || have.Format != d.Format) {
        d.Usage = D3D11_USAGE_STAGING;
        d.BindFlags = 0;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        d.MiscFlags = 0;
        staging.Reset();
        if (FAILED(dev_->CreateTexture2D(&d, nullptr, &staging))) return;
    }
    ctx_->CopyResource(staging.Get(), from.tex.Get());
    read.pending[slot] = true;
    read.scale[slot] = from.scale;
    read.next = (slot + 1) % kReadSlots;
}

void D3D11Backend::LandCpuReads() {
    for (auto& [base, read] : cpu_reads_) {
        xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
        for (uint32_t i = 0; i < kReadSlots; i++) {
            uint32_t slot = (read.next + i) % kReadSlots;
            if (!read.pending[slot]) continue;
            D3D11_MAPPED_SUBRESOURCE m{};
            HRESULT hr = ctx_->Map(read.staging[slot].Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
            if (hr == DXGI_ERROR_WAS_STILL_DRAWING) break;
            read.pending[slot] = false;
            if (FAILED(hr)) continue;
            WriteTexels(static_cast<const uint8_t*>(m.pData), m.RowPitch, read.scale[slot], t);
            ctx_->Unmap(read.staging[slot].Get(), 0);
        }
    }
}

void D3D11Backend::CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r) {
    bool ms = src.samples > 1;
    Pass pass = ms ? Pass::ResolveMs : Pass::Resolve;
    if (!EnsurePass(pass)) return;
    float ss = src.scale;
    float ds = dst.scale;
    float k = ss / ds;
    Rect span{r.dst_x, r.dst_y, r.dst_x + r.rect.x2 - r.rect.x1, r.dst_y + r.rect.y2 - r.rect.y1};
    RECT to = HostRect(span, ds);
    float bias = src.depth ? 1.0f : std::exp2(float(r.exp_bias));
    PassConstants c;
    c.rect[0] = r.rect.x1 * ss + (to.left - r.dst_x * ds) * k;
    c.rect[1] = r.rect.y1 * ss + (to.top - r.dst_y * ds) * k;
    c.rect[2] = (to.right - to.left) * k;
    c.rect[3] = (to.bottom - to.top) * k;
    c.opts[0] = float(src.samples);
    c.opts[1] = src.depth ? 1.0f : 0.0f;
    c.opts[3] = bias;
    c.swizzle[0] = r.swap && !src.depth ? kRedBlueSwizzle : kIdentitySwizzle;
    D3D11_VIEWPORT vp{float(to.left), float(to.top), float(to.right - to.left), float(to.bottom - to.top), 0, 1};
    RECT sc{0, 0, LONG(std::ceil(dst.width * ds)), LONG(std::ceil(dst.height * ds))};
    RunPass(pass, dst.rtv[std::min(r.dst_face, dst.faces - 1)].Get(), src.srv.Get(), c, vp, sc);
}


void D3D11Backend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = std::max<LONG>(rc.right - rc.left, 1);
    uint32_t h = std::max<LONG>(rc.bottom - rc.top, 1);
    if (w == swap_w_ && h == swap_h_) return;
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    bb_rtv_.Reset();
    ctx_->Flush();
    swap_->ResizeBuffers(kFrames, w, h, kSwapFormat, tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
    ComPtr<ID3D11Texture2D> bb;
    swap_->GetBuffer(0, IID_PPV_ARGS(&bb));
    dev_->CreateRenderTargetView(bb.Get(), nullptr, &bb_rtv_);
    swap_w_ = w;
    swap_h_ = h;
    Unbind();
}

// letterboxed at app::DisplayAspect
void D3D11Backend::BlitToSwap(ID3D11ShaderResourceView* src, uint32_t swizzle, uint32_t w, uint32_t h) {
    float aspect = app::DisplayAspect();
    float vw = std::min(float(swap_w_), swap_h_ * aspect);
    float vh = vw / aspect;
    PassConstants c;
    c.rect[2] = float(w);
    c.rect[3] = float(h);
    c.opts[0] = 1;
    c.swizzle[0] = swizzle;
    D3D11_VIEWPORT vp{(swap_w_ - vw) / 2, (swap_h_ - vh) / 2, vw, vh, 0, 1};
    RECT sc{0, 0, LONG(swap_w_), LONG(swap_h_)};
    RunPass(Pass::ResolveFilter, bb_rtv_.Get(), src, c, vp, sc, &gamma_);
}

void D3D11Backend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    app::PrepareUiAtlas();
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    app::DrawAchievementPopup();
    ImGui::Render();
    ctx_->OMSetRenderTargets(1, bb_rtv_.GetAddressOf(), nullptr);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    Unbind();
}

// waits for the GPU
void D3D11Backend::SaveSwap() {
    ComPtr<ID3D11Texture2D> bb;
    if (FAILED(swap_->GetBuffer(0, IID_PPV_ARGS(&bb)))) return;
    D3D11_TEXTURE2D_DESC d;
    bb->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    d.MiscFlags = 0;
    ComPtr<ID3D11Texture2D> staging;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &staging))) return;
    ctx_->CopyResource(staging.Get(), bb.Get());
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx_->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return;
    SaveScreenshot(d.Width, d.Height, static_cast<const uint8_t*>(m.pData), m.RowPitch);
    ctx_->Unmap(staging.Get(), 0);
}

void D3D11Backend::ShowFrame(const xenos::TextureFetch& t) {
    float black[4] = {0, 0, 0, 1};
    ctx_->ClearRenderTargetView(bb_rtv_.Get(), black);
    auto resolved = resolved_.find(ResolvedKey(t.base, 0));
    if (resolved != resolved_.end() && resolved->second.srv) {
        Resolved& r = resolved->second;
        uint32_t w = uint32_t(std::ceil(r.width * r.scale));
        uint32_t h = uint32_t(std::ceil(r.height * r.scale));
        BlitToSwap(r.srv.Get(), Swizzle(t), w, h);
    } else if (Texture* tex = EnsureTexture(t)) {
        if (!tex->views[0]) {
            D3D11_SHADER_RESOURCE_VIEW_DESC v{};
            v.Format = tex->format;
            v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            v.Texture2D.MipLevels = tex->levels;
            dev_->CreateShaderResourceView(tex->res.Get(), &v, &tex->views[0]);
        }
        BlitToSwap(tex->views[0].Get(), Swizzle(t), t.width, t.height);
    }
    if (g_screenshot.exchange(false)) SaveSwap();
    RenderUi();
    app::Pace();  // fps cap right before present
    bool vsync = app::Get().vsync;
    HRESULT hr = swap_->Present(vsync ? 1 : 0, !vsync && tearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
    app::Presented();
    if (FAILED(hr) && !std::exchange(present_failed_, true)) {
        uint32_t why = uint32_t(dev_->GetDeviceRemovedReason());
        LOGE("D3D11: present failed %08X, device removed for %08X", uint32_t(hr), why);
    }
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) lost_ = true;
    // flip model unbinds the back buffer at present
    Unbind();
}

void D3D11Backend::Present(const uint32_t front[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(front);
    if (cap_) {
        FinishCapture(t);
    } else if (g_capture.exchange(false)) {
        StartCapture();
    }
    ResizeSwap();
    Unmap();
    ShowFrame(t);
    uint32_t f = uint32_t(frame_ % kFrames);
    ctx_->End(frame_done_[f].Get());
    frame_issued_[f] = true;
    if (fence_) {
        ctx4_->Signal(fence_.Get(), ++fence_value_);
        latency::Submitted(latency_fence_, fence_value_);
    }
    presents_++;
    frame_++;
    HashAhead();
    frame_textures_.clear();
    tex_epoch_++;
    WaitFrame(uint32_t(frame_ % kFrames));
    LandCpuReads();
    if (texturedumper::Update()) ReleasePackTextures();
    latency::Executed();

    fps_frames_++;
    auto now = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(now - fps_start_).count();
    if (secs >= 0.5) {
        fps_ = fps_frames_ / secs;
        fps_frames_ = 0;
        fps_start_ = now;
    }
    if (diag::Perf()) LogPerf();
    ApplySettings();
}

// render scale or MSAA changed: targets remade
void D3D11Backend::ApplySettings() {
    tex_epoch_++;
    float scale = std::min(app::RenderScale(guest_h_), float(max_size_) / float(std::max(guest_w_, guest_h_)));
    if (scale != scale_) {
        DropTargets();
        scale_ = scale;
        LOGR("D3D11: render scale %.3f", scale_);
    }
    if (app::Get().msaa != msaa_set_) {
        DropTargets();
        msaa_set_ = app::Get().msaa;
        msaa_ = Samples(msaa_set_);
    }
}


void D3D11Backend::StartCapture() {
    std::filesystem::path root = diag::CaptureDir();
    if (root.empty()) root = app::ExeDir() / "captures";
    cap_dir_ = root / ("frame_" + std::to_string(presents_));
    std::error_code ec;
    std::filesystem::create_directories(cap_dir_, ec);
    cap_ = _wfopen((cap_dir_ / "draws.txt").c_str(), L"w");
    cap_i_ = 0;
    cap_rt_ = nullptr;
    cap_shaders_.clear();
    if (cap_) LOGR("capture: frame %llu into %ls", static_cast<unsigned long long>(presents_), cap_dir_.c_str());
}

void D3D11Backend::FinishCapture(const xenos::TextureFetch& front) {
    CapStep(nullptr);
    auto resolved = resolved_.find(ResolvedKey(front.base, 0));
    if (resolved != resolved_.end() && resolved->second.srv) {
        Resolved& r = resolved->second;
        uint32_t w = uint32_t(std::ceil(r.width * r.scale));
        uint32_t h = uint32_t(std::ceil(r.height * r.scale));
        CapSave(r.srv.Get(), 1, false, w, h, "present");
    }
    std::fclose(cap_);
    cap_ = nullptr;
    LOGR("capture: %u steps saved", cap_i_);
}

bool D3D11Backend::CapStep(Target* rt) {
    if (rt == cap_rt_) return false;
    Target* last = std::exchange(cap_rt_, rt);
    if (last) {
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_%u_%ux%u", cap_i_, last->surface.base, last->width, last->height);
        CapSave(*last, name);
    }
    return last != nullptr;
}

void D3D11Backend::CapSave(Target& t, const std::string& name) {
    CapSave(t.srv.Get(), t.samples, t.depth, t.w, t.h, name);
}

// 8-bit copy as BMP; waits for the GPU
void D3D11Backend::CapSave(ID3D11ShaderResourceView* srv, uint32_t samples, bool depth, uint32_t w, uint32_t h,
                           const std::string& name) {
    Pass pass = samples > 1 ? Pass::ResolveMs : Pass::Resolve;
    if (!srv || !w || !h || !EnsurePass(pass)) return;
    D3D11_TEXTURE2D_DESC d{w, h, 1, 1, DXGI_FORMAT_B8G8R8A8_UNORM, {1, 0}, D3D11_USAGE_DEFAULT,
                           D3D11_BIND_RENDER_TARGET, 0, 0};
    ComPtr<ID3D11Texture2D> copy;
    ComPtr<ID3D11RenderTargetView> rtv;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &copy)) ||
        FAILED(dev_->CreateRenderTargetView(copy.Get(), nullptr, &rtv))) {
        return;
    }
    PassConstants c;
    c.rect[2] = float(w);
    c.rect[3] = float(h);
    c.opts[0] = float(samples);
    c.opts[1] = depth ? 1.0f : 0.0f;
    D3D11_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    RECT sc{0, 0, LONG(w), LONG(h)};
    RunPass(pass, rtv.Get(), srv, c, vp, sc);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &staging))) return;
    ctx_->CopyResource(staging.Get(), copy.Get());
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx_->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return;
    std::vector<uint8_t> px(size_t(w) * h * 4);
    auto* p = static_cast<const uint8_t*>(m.pData);
    for (uint32_t y = 0; y < h; y++) std::memcpy(&px[size_t(y) * w * 4], p + size_t(y) * m.RowPitch, w * 4);
    ctx_->Unmap(staging.Get(), 0);
    WriteBmp(cap_dir_ / (name + ".bmp"), w, h, px);
}

void D3D11Backend::CapShader(const Shader* sh, const ShaderOptions& opt, const Variant* v) {
    if (!cap_shaders_.insert(v).second) return;
    ShaderInfo info;
    std::string hlsl = TranslateShader(sh->stage, sh->code.data(), sh->code.size(), opt, info, ShaderTarget::Dxbc);
    std::filesystem::path dir = cap_dir_ / "shaders";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char name[32];
    std::snprintf(name, sizeof(name), "%p.hlsl", static_cast<const void*>(v));
    std::ofstream(dir / name, std::ios::binary) << hlsl;
}


void D3D11Backend::BeginQuery(uint32_t q) {
    q %= kQuerySlots;
    if (!queries_[q]) {
        D3D11_QUERY_DESC qd{D3D11_QUERY_OCCLUSION, 0};
        if (FAILED(dev_->CreateQuery(&qd, &queries_[q]))) return;
    }
    open_[q] = 1;
    ctx_->Begin(queries_[q].Get());
}

void D3D11Backend::EndQuery(uint32_t q) {
    q %= kQuerySlots;
    if (!open_[q]) return;
    open_[q] = 0;
    query_scales_[q] = drawn_scale_;
    ctx_->End(queries_[q].Get());
}

bool D3D11Backend::QueryResult(uint32_t q, uint32_t& samples) {
    q %= kQuerySlots;
    if (open_[q] || !queries_[q]) return false;
    UINT64 count = 0;
    if (ctx_->GetData(queries_[q].Get(), &count, sizeof(count), 0) != S_OK) return false;
    samples = TitleSamples(count, query_scales_[q]);
    return true;
}

}  // namespace

std::unique_ptr<Backend> CreateD3D11Backend() { return std::make_unique<D3D11Backend>(); }

}  // namespace gpu
