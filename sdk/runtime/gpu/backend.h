#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>

#include "app/app.h"
#include "gpu/shader_object.h"
#include "gpu/state.h"

namespace gpu {

constexpr bool kWideTaps = false;      // HeldResolve keeps the glows at 1x instead
constexpr bool kBarycentrics = false;  // the prebuilt shaders go without
constexpr uint32_t kQuerySlots = 4096;  // occlusion query numbers wrap here

inline uint32_t TitleSamples(uint64_t host, float scale) {
    double title = scale != 1.0f ? double(host) / (double(scale) * double(scale)) : double(host);
    return title + 0.5 < double(UINT32_MAX) ? uint32_t(title + 0.5) : UINT32_MAX;
}

inline bool LookupResolve(uint32_t w, uint32_t h) { return (w < h ? w : h) <= 32; }
// a lookup table is read by colour, not by screen position
inline bool SceneCopy(uint32_t w, uint32_t h, uint32_t faces) { return faces == 1 && !LookupResolve(w, h); }
inline bool HeldResolve(uint32_t w, uint32_t h, const Rect& rect, bool depth) {
    uint32_t rw = uint32_t(rect.x2 - rect.x1);
    uint32_t rh = uint32_t(rect.y2 - rect.y1);
    return LookupResolve(w, h) || (!depth && rw * 2 <= w && rh * 2 <= h);
}

inline float ResolveScale(uint32_t w, uint32_t h, const Rect& rect, bool depth, float scale) {
    if (LookupResolve(w, h)) return 1.0f;
    return scale > 1 && HeldResolve(w, h, rect, depth) ? 1.0f : scale;
}

struct FrameBox {
    float x, y, w, h;
};
// the frame in a window, on whole pixels so they map 1:1
inline FrameBox FitFrame(uint32_t w, uint32_t h) {
    float aspect = app::FrameAspect();
    float fw = std::ceil((std::min)(float(w), h * aspect) - 0.01f);
    float fh = std::ceil((std::min)(float(h), w / aspect) - 0.01f);
    return {std::floor((w - fw) / 2), std::floor((h - fh) / 2), fw, fh};
}
// the pixels a scaled size covers, one over the box is cut
inline float ShownSize(float size, float box) {
    size = std::round(size);
    return size == box + 1 ? box : size;
}
// averages the whole pixel: linear filtering reads only 2x2 texels
inline constexpr const char* kShownHlsl = R"(
float4 Shown(Texture2D<float4> img, SamplerState ls, float2 uv) {
    float2 size;
    img.GetDimensions(size.x, size.y);
    float2 span = abs(float2(ddx(uv.x), ddy(uv.y)));
    if (max(span.x, span.y) < 1.001) return img.SampleLevel(ls, uv / size, 0);
    span = max(span, 1);
    float2 from = uv - span / 2;
    float2 to = uv + span / 2;
    int2 first = int2(floor(from + 0.001));
    int2 end = int2(ceil(to - 0.001));
    float4 sum = 0;
    float area = 0;
    for (int y = first.y; y < end.y; y++) {
        for (int x = first.x; x < end.x; x++) {
            float2 part = min(to, float2(x, y) + 1) - max(from, float2(x, y));
            sum += img.Load(int3(clamp(int2(x, y), 0, int2(size) - 1), 0)) * part.x * part.y;
            area += part.x * part.y;
        }
    }
    return sum / area;
}
)";

// enabled stencil, or a depth compare that can fail
inline bool DepthTested(uint32_t depth_control) {
    return (depth_control & 1) || ((depth_control & 2) && (depth_control >> 4 & 7) != 7);
}

// under 1x only depth tested targets shrink: lookups and 2D stay whole
class ShrunkTargets {
public:
    void Tested(uint64_t target) { tested_.insert(target); }
    void Lookup(uint64_t target) { lookups_.insert(target); }
    float Scale(uint64_t target, float scale) const {
        return scale >= 1 || (tested_.count(target) && !lookups_.count(target)) ? scale : 1.0f;
    }

private:
    std::unordered_set<uint64_t> tested_;
    std::unordered_set<uint64_t> lookups_;
};

// CreateShader and Info: title's thread, the rest: render thread
class Backend {
public:
    virtual ~Backend() = default;
    virtual bool Init(uint32_t width, uint32_t height) = 0;
    // State::ps may be null
    Shader* CreateShader(ShaderStage stage, const uint32_t* code, size_t dwords);
    const ShaderInfo& Info(const Shader* s) const { return s->info; }
    virtual void Adopt(Shader& /*s*/, const std::string& /*hlsl*/) {}
    virtual void Draw(const State& s, const DrawArgs& a) = 0;
    // get fills draw i, once each, in order
    using DrawSource = std::function<void(size_t, const State*&, const DrawArgs*&)>;
    using DrawFinish = std::function<void(size_t)>;
    virtual bool BatchesDraws() const { return false; }
    virtual void DrawBatch(size_t count, const DrawSource& get, const DrawFinish& finish = {}) {
        for (size_t i = 0; i < count; i++) {
            const State* s = nullptr;
            const DrawArgs* a = nullptr;
            get(i, s, a);
            if (finish) finish(i);
            Draw(*s, *a);
        }
    }
    virtual void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
                       const Rect* rect) = 0;
    virtual void Resolve(const State& s, const ResolveArgs& r) = 0;
    // texture copies through guest memory
    virtual void Copy(const CopyArgs&) {}
    // lands exports the CPU is about to read, waits for the GPU
    virtual void ReadExports(uint32_t /*base*/) {}
    virtual void Present(const uint32_t front[6]) = 0;
    virtual void SetGamma(const uint16_t* /*ramp*/) {}
    virtual void BeginQuery(uint32_t query) = 0;
    virtual void EndQuery(uint32_t query) = 0;
    virtual bool QueryResult(uint32_t query, uint32_t& samples) = 0;
    // big endian fence, written once the commands before ran
    virtual void Signal(uint32_t* where, uint32_t value) { *where = value; }
    virtual void PassSignals() {}
    // the oldest one not run yet passes now; true while later ones wait
    virtual bool PassNextSignal() { return false; }
    virtual void Run(std::function<void(Backend&, uint64_t)> job) { job(*this, 0); }
    // n values at p for RenderHooks::Command, in order with the draws
    virtual void HookCommand(const State&, uint32_t /*id*/, const float* /*p*/, uint32_t /*n*/) {}
    // any thread
    virtual bool Lost() { return false; }
};

std::unique_ptr<Backend> CreateBackend();
std::unique_ptr<Backend> CreateD3D11Backend();
std::unique_ptr<Backend> CreateVulkanBackend();
bool Supported(app::Renderer r);
void LogSupport();
// setting's backend, null for one this build lacks
std::unique_ptr<Backend> CreateRenderer(app::Renderer setting);
// records on the title's thread, runs on a render thread (threaded.cpp)
std::unique_ptr<Backend> Threaded(app::Renderer renderer);
[[noreturn]] void NoRenderer();

// nits
struct HdrDisplay {
    bool on = false;
    float peak = 1000;
    float paper = 200;
};
// render thread; looked up again on a monitor or HDR change
HdrDisplay UpdateHdrDisplay();
bool HdrOn();  // what the last look up found, any thread
// frame t0, overlay t1; b1: SDR white, peak nits, SDR mode
extern const char kHdr10Hlsl[];
// three float4 rows; false leaves them alone
bool FrameColour(float rows[12]);

// F3: save the next frame under diag::CaptureDir
inline std::atomic<bool> g_capture{false};

}  // namespace gpu
