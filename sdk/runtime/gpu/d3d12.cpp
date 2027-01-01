#include "gpu/backend.h"
#include "gpu/capture.h"
#include "gpu/compiler.h"
#include "gpu/hooks_common.h"
#include "gpu/latency.h"
#include "gpu/recipes.h"
#include "gpu/screenshot.h"
#include "gpu/memexport.h"
#include "gpu/render_hooks.h"
#include "gpu/shaders.h"
#include "gpu/still_buffers.h"
#include "gpu/video_memory.h"
#include "gpu/texturedumper.h"
#include "gpu/volumes.h"
#include "gpu/xenos_format.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <immintrin.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "app/app.h"
#include "backends/imgui_impl_dx12.h"
#include "backends/imgui_impl_win32.h"
#include "core/diag.h"
#include "core/log.h"
#include "imgui.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace gpu {
namespace {

struct Variant {
    ShaderInfo info;
    std::vector<uint8_t> dxil;
    uint64_t key = 0;  // so a cached pipeline of other DXIL never matches
    std::atomic<bool> building{false};
    Wanted wanted{0};
    const Shader* source = nullptr;
    ShaderOptions opt;
};

struct DxilShader final : ShaderHost {
    std::unordered_map<uint64_t, std::unique_ptr<Variant>> variants;
};

DxilShader& Host(const Shader* s) { return static_cast<DxilShader&>(*s->host[size_t(ShaderTarget::Dxil)]); }

using Microsoft::WRL::ComPtr;

class FenceWaiter final : public latency::FrameFence {
public:
    explicit FenceWaiter(ComPtr<ID3D12Fence> fence)
        : fence_(std::move(fence)), event_(CreateEventW(nullptr, FALSE, FALSE, nullptr)) {}
    ~FenceWaiter() override { CloseHandle(event_); }
    void Wait(uint64_t value) override {
        if (fence_->GetCompletedValue() < value && SUCCEEDED(fence_->SetEventOnCompletion(value, event_))) {
            WaitForSingleObject(event_, INFINITE);
        }
    }

private:
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_;
};

constexpr int kFrames = 3;
// first chunk of a frame, each next one twice the last
constexpr uint64_t kDrawUploads = 16ull << 20;
constexpr uint64_t kDrawConsts = 64ull << 10;    // the constants and padding of those, at most
constexpr uint64_t kUploadChunk = kDrawUploads;  // the render thread's, which any draw fits once a wait empties it
constexpr uint64_t kLaneChunk = 4ull << 20;      // each batch lane's
constexpr uint64_t kTexelChunk = 8ull << 20;     // texture data
constexpr uint64_t kGrownChunk = 64ull << 20;    // chunks stop doubling here
constexpr uint32_t kViewsPerFrame = 1u << 18;
constexpr uint32_t kLanes = 8;
constexpr size_t kLaneDraws = 64;
constexpr uint32_t kSamplerCount = kSamplerHeapSlots;
constexpr uint32_t kSamplerHeaps = 8;
constexpr uint32_t kRtvCount = 1024;
constexpr uint32_t kDsvCount = 256;
constexpr uint32_t kQueryCount = kQuerySlots;
constexpr uint32_t kCapQueries = 16384;  // draws a capture counts samples for
constexpr uint32_t kVsTextures = 16;
constexpr uint32_t kPsTextures = 32;
constexpr uint32_t kTextureViews = 16384;
constexpr uint32_t kConstBytes = 256 * 16;
constexpr uint32_t kCbAlign = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;
constexpr uint32_t kEdramTiles = 2048;
constexpr uint32_t kTileRows = 16;
constexpr DXGI_FORMAT kSwapFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr uint32_t kNullRtv = kRtvCount + kFrames;
constexpr DXGI_FORMAT kNullRtvFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
constexpr DXGI_FORMAT kHdr10Format = DXGI_FORMAT_R10G10B10A2_UNORM;
constexpr DXGI_FORMAT kOutFrameFormat = DXGI_FORMAT_R16G16B16A16_UNORM;  // the frame before HDR10 encodes it
constexpr uint32_t kOutRtv = kNullRtv + 1;  // HDR10's frame and overlay targets
constexpr uint32_t kOutTargets = 2;

enum : uint32_t {
    kRootVsConsts,
    kRootPsConsts,
    kRootFlow,
    kRootDraw,
    kRootFetch,
    kRootVsViews,
    kRootPsViews,
    kRootVsSamplers,
    kRootPsSamplers,
    kRootSamplerHeap,
    kRootExports,      // the buffer of a draw's memory exports
    kRootCount,
};

uint32_t Bits(uint32_t v, uint32_t at, uint32_t n) { return v >> at & ((1u << n) - 1); }
int32_t SignedBits(uint32_t v, uint32_t at, uint32_t n) { return int32_t(Bits(v, at, n) << (32 - n)) >> (32 - n); }

uint32_t Be32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

// 32 bytes of big endian floats in host order
void SwapBlock(const uint8_t* be, uint8_t* to) {
    const __m128i order = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(be));
    __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(be + 16));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(to), _mm_shuffle_epi8(lo, order));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(to + 16), _mm_shuffle_epi8(hi, order));
}

// GPU addresses are physical, read through the 4 KB window
const uint8_t* Guest(uint32_t address) { return mem::Base() + mem::VirtualFromPhysical(address); }

D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d;
}

D3D12_RESOURCE_DESC TextureDesc(DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t depth = 1, uint32_t mips = 1,
                                bool volume = false) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = std::max(w, 1u);
    d.Height = std::max(h, 1u);
    d.DepthOrArraySize = UINT16(std::max(depth, 1u));
    d.MipLevels = UINT16(std::max(mips, 1u));
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    return d;
}

// held in the closest host format with at least their range
DXGI_FORMAT ColorFormat(uint32_t f) {
    switch (f) {
        case 0: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case 1: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        case 2:
        case 10: return DXGI_FORMAT_R10G10B10A2_UNORM;
        case 4:
        case 6: return DXGI_FORMAT_R16G16_FLOAT;
        case 14: return DXGI_FORMAT_R32_FLOAT;
        case 15: return DXGI_FORMAT_R32G32_FLOAT;
        default: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    }
}
DXGI_FORMAT ColorResourceFormat(uint32_t f) { return f <= 1 ? DXGI_FORMAT_R8G8B8A8_TYPELESS : ColorFormat(f); }
DXGI_FORMAT ColorReadFormat(uint32_t f) { return f <= 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : ColorFormat(f); }
bool WideColor(uint32_t f) { return f == 5 || f == 7 || f == 15; }

// D3D12 compare = console's + 1; depth mostly stored reversed
D3D12_COMPARISON_FUNC Compare(uint32_t f) { return D3D12_COMPARISON_FUNC(f + 1); }
D3D12_COMPARISON_FUNC DepthCompare(uint32_t f) {
    if (g_title_depth) return Compare(f);
    static const uint8_t kSwap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return Compare(kSwap[f & 7]);
}

// D3D blends per channel: alpha needed in r, g and b
bool ColourByConstantAlpha(const uint32_t blend[4]) {
    bool alpha = false;
    for (uint32_t i = 0; i < 4; i++) {
        for (uint32_t f : {Bits(blend[i], 0, 5), Bits(blend[i], 8, 5)}) {
            if (f == 12 || f == 13) return false;
            alpha |= f == 14 || f == 15;
        }
    }
    return alpha;
}

D3D12_BLEND BlendFactor(uint32_t f, bool alpha) {
    switch (f) {
        case 0: return D3D12_BLEND_ZERO;
        case 1: return D3D12_BLEND_ONE;
        case 4: return alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
        case 5: return alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
        case 6: return D3D12_BLEND_SRC_ALPHA;
        case 7: return D3D12_BLEND_INV_SRC_ALPHA;
        case 8: return alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
        case 9: return alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
        case 10: return D3D12_BLEND_DEST_ALPHA;
        case 11: return D3D12_BLEND_INV_DEST_ALPHA;
        case 12:
        case 14: return D3D12_BLEND_BLEND_FACTOR;
        case 13:
        case 15: return D3D12_BLEND_INV_BLEND_FACTOR;
        case 16: return D3D12_BLEND_SRC_ALPHA_SAT;
        default: return D3D12_BLEND_ONE;
    }
}

D3D12_BLEND_OP BlendOp(uint32_t f) {
    switch (f) {
        case 1: return D3D12_BLEND_OP_SUBTRACT;
        case 2: return D3D12_BLEND_OP_MIN;
        case 3: return D3D12_BLEND_OP_MAX;
        case 4: return D3D12_BLEND_OP_REV_SUBTRACT;
        default: return D3D12_BLEND_OP_ADD;
    }
}

D3D12_TEXTURE_ADDRESS_MODE AddressMode(uint32_t clamp) {
    switch (clamp) {
        case 0: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        case 1: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
        case 3:
        case 5:
        case 7: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE;
        case 6: return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
        default: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    }
}

// a console render target as this renderer holds it
struct Target : TargetBase {
    ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    uint32_t view = 0;        // RTV or DSV slot
    uint32_t draws = 0;       // since its last resolve
    uint32_t soft_draws = 0;  // of those, passes that shrank or blurred an upscaled resolve
    bool drawn = false;       // since its last resolve
    bool waited = false;      // a draw into it was left out since then, its shaders still building
};

constexpr uint32_t kNoView = ~0u;

// the hooks' picture, owned or lent
struct Pic : Picture {
    ID3D12Resource* res = nullptr;
    D3D12_RESOURCE_STATES* state = nullptr;
    DXGI_FORMAT read = DXGI_FORMAT_UNKNOWN;  // as shaders read it
    uint32_t samples = 1;
    uint32_t view = kNoView;
    ComPtr<ID3D12Resource> own;
    D3D12_RESOURCE_STATES own_state = D3D12_RESOURCE_STATE_COPY_DEST;
    // ReadTexel's copies, the submission each lands in, 0 for none
    ComPtr<ID3D12Resource> texel[kFrames];
    uint64_t fence[kFrames] = {};
    uint32_t next = 0;
};

constexpr DXGI_FORMAT kDepthRead = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
constexpr DXGI_FORMAT kStencilRead = DXGI_FORMAT_X32_TYPELESS_G8X24_UINT;

// null reads zero
D3D12_SHADER_RESOURCE_VIEW_DESC PictureView(const Pic* p) {
    bool ms = p && p->samples > 1;
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = p ? p->read : DXGI_FORMAT_R8G8B8A8_UNORM;
    v.ViewDimension = ms ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (ms) return v;  // a multisampled view takes the plane from its format
    v.Texture2D.MipLevels = 1;
    v.Texture2D.PlaneSlice = v.Format == kStencilRead ? 1 : 0;
    return v;
}

// by PassBlend
constexpr D3D12_BLEND kPassSrc[] = {D3D12_BLEND_ONE, D3D12_BLEND_ONE, D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_ZERO,
                                    D3D12_BLEND_ONE};
constexpr D3D12_BLEND kPassDest[] = {D3D12_BLEND_ZERO, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA,
                                     D3D12_BLEND_SRC_COLOR, D3D12_BLEND_ONE};

struct Shown {
    ID3D12Resource* res;
    D3D12_RESOURCE_STATES* state;
    float shift = 0;
    bool planar = false;
    bool soft = false;    // Resolved::soft
    bool copy = false;    // SceneCopy
};

struct ResolveShift {
    uint32_t slots = 0;
    uint32_t point = 0;
    uint32_t depth = 0;  // of point, depth textures (DrawConstants::depth_ps)
    uint32_t copies = 0;  // colour copies of the scene (DrawConstants::copies_ps)
    float shift = 0;
    uint32_t screens = 0;  // of slots, colour resolves past scale 1
    uint32_t soft = 0;     // of screens, Resolved::soft ones
    uint32_t width = 0;    // the largest of screens as fetched, title texels
    uint32_t height = 0;
    uint32_t soft_width = 0;  // the largest of soft
    uint32_t soft_height = 0;
};

void NoteScreen(ResolveShift& r, const xenos::TextureFetch& t, bool soft, uint32_t slot) {
    r.screens |= 1u << slot;
    r.width = std::max(r.width, t.width);
    r.height = std::max(r.height, t.height);
    if (!soft) return;
    r.soft |= 1u << slot;
    r.soft_width = std::max(r.soft_width, t.width);
    r.soft_height = std::max(r.soft_height, t.height);
}

// wide and blur taps; true when the draw shrinks or blurs
bool WidenTaps(const ResolveShift& r, uint32_t taps, uint32_t w, uint32_t h, DrawConstants& c) {
    c.wide_ps = kWideTaps ? r.screens & ~r.point : 0;
    c.wide_scale = 2 * r.shift + 1;
    c.blur_ps = c.wide_ps & r.soft & taps;
    bool shrinks = c.wide_ps && (r.width > w || r.height > h);
    bool grows = w > r.soft_width && h > r.soft_height;
    return shrinks || (c.blur_ps && !grows);
}

struct Texture {
    ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COPY_DEST;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint64_t hash = 0;
    uint64_t checked = ~0ull;
    uint8_t flags = 0;         // RenderHooks::Decoded's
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
};

// pool thread, or the render thread when wanted first
enum HashState : uint32_t { kHashWaiting, kHashTaken, kHashDone };
void TakeHash(Texture& tex);

struct Resolved {
    ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t view = 0;
    float scale = 1;
    uint32_t faces = 1;
    bool half_centres = false;
    uint32_t levels = 1;
    int32_t copied = -1;
    bool soft = false;    // drawn only by shrinking or blurring passes
    uint32_t guest_bytes = 0;  // of the console's texture
    uint64_t written = 0;      // resolves_ at its last resolve or copy
    uint64_t used = 0;         // presents_ when last written or read
};

constexpr uint32_t kReadSlots = 4;

// CPU-read texture: resolves copied back to guest memory
struct CpuRead {
    uint32_t fetch[6] = {};
    ComPtr<ID3D12Resource> buffer[kReadSlots];
    uint64_t fence[kReadSlots] = {};
    uint32_t row_pitch[kReadSlots] = {};
    float scale[kReadSlots] = {};
    uint32_t next = 0;
    Resolved title_copy;  // an upscaled resolve at title size, so only title texels come back
};

// GPU writes, CPU reads in place
struct Exports {
    ExportStream stream;
    ComPtr<ID3D12Resource> buffer;
    uint8_t* map = nullptr;
    bool pending = false;  // drawn to since its elements went to guest memory
};

struct PipelineKey {
    uint64_t vs = 0;
    uint64_t ps = 0;
    uint32_t rt_formats[4] = {};
    uint32_t ds_format = 0;
    uint32_t samples = 1;
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t color_control = 0;
    uint32_t depth_control = 0;
    uint32_t stencil = 0;
    uint32_t su_mode = 0;
    float poly_offset[2] = {};
    uint32_t topology = 0;
    uint32_t strip_cut = 0;
    uint32_t depth_bounds = 0;
};

// cache/pipelines.bin: header, then record + driver's blob per pipeline
constexpr uint32_t kPipelineCacheMagic = 0x3A505358;
struct PipelineRecord {
    uint64_t key = 0;  // PipelineKey's hash
    uint32_t blob_size = 0;
    uint32_t unused = 0;
};
using PipelineBlobs = std::unordered_map<uint64_t, D3D12_CACHED_PIPELINE_STATE>;

// earlier versions kept the DXIL too
constexpr uint32_t kOldPipelineCacheMagic = 0x38505358;
struct OldPipelineRecord {
    PipelineKey key;
    uint32_t vs_size = 0;
    uint32_t ps_size = 0;
    uint32_t blob_size = 0;
    uint32_t unused = 0;
};

struct BuiltPipeline {
    PipelineKey key;
    D3D12_SHADER_BYTECODE vs{};
    D3D12_SHADER_BYTECODE ps{};
    D3D12_CACHED_PIPELINE_STATE blob{};  // none: made whole
    ComPtr<ID3D12PipelineState> pso;
};

// the pipelines of a render scale and MSAA to come
struct PipelinesAhead {
    float scale = 1;
    uint32_t msaa_set = 0;
    uint32_t msaa = 1;
    Recipes::Set set;  // making points into it
    std::vector<BuiltPipeline> making;
    std::atomic<size_t> left{0};
    std::atomic<bool> cancel{false};
    std::atomic<bool> done{false};
};


struct UploadChunk {
    ComPtr<ID3D12Resource> res;
    uint8_t* map = nullptr;
    uint64_t size = 0;
    uint64_t used = 0;
    uint32_t idle = 0;
};

constexpr uint32_t kChunkIdleTurns = 600;

struct UploadChunks {
    std::vector<UploadChunk> list;
    size_t at = 0;
};

struct Frame {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12CommandAllocator> still_alloc;
    UploadChunks texels;
    uint64_t fence = 0;
    std::vector<ComPtr<ID3D12Resource>> garbage;
};

struct TargetViews {
    SIZE_T rtv[4] = {};
    SIZE_T dsv = 0;
};

struct Alloc {
    ID3D12Resource* res;
    uint64_t offset;
    uint8_t* cpu;
    D3D12_GPU_VIRTUAL_ADDRESS gpu;
};

UploadChunk MakeChunk(ID3D12Device* dev, uint64_t size) {
    UploadChunk c;
    c.size = size;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC bd = BufferDesc(size);
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                 IID_PPV_ARGS(&c.res));
    c.res->Map(0, nullptr, reinterpret_cast<void**>(&c.map));
    return c;
}

// video memory shared by many resources
struct SharedHeap {
    ComPtr<ID3D12Heap> heap;
    Ranges free;
};

struct Place {
    std::list<SharedHeap>* heaps;
    std::list<SharedHeap>::iterator heap;
    uint64_t at;
    uint64_t size;
};

// offset of size bytes, in a new chunk when full
uint64_t Room(ID3D12Device* dev, UploadChunks& chunks, uint64_t size, uint64_t align, uint64_t least) {
    for (; chunks.at < chunks.list.size(); chunks.at++) {
        const UploadChunk& c = chunks.list[chunks.at];
        uint64_t o = (c.used + align - 1) & ~(align - 1);
        if (o + size <= c.size) return o;
    }
    uint64_t grown = chunks.list.empty() ? 0 : std::min(chunks.list.back().size * 2, kGrownChunk);
    chunks.list.push_back(MakeChunk(dev, std::max({size, least, grown})));
    return 0;
}

Alloc Take(UploadChunks& chunks, uint64_t offset, uint64_t size) {
    UploadChunk& c = chunks.list[chunks.at];
    c.used = offset + size;
    return {c.res.Get(), offset, c.map + offset, c.res->GetGPUVirtualAddress() + offset};
}

void Recycle(UploadChunks& chunks) {
    if (chunks.list.empty()) return;
    for (size_t i = 0; i < chunks.list.size(); i++) {
        UploadChunk& c = chunks.list[i];
        c.idle = i <= chunks.at ? 0 : c.idle + 1;
        c.used = 0;
    }
    while (chunks.list.size() > chunks.at + 1 && chunks.list.back().idle > kChunkIdleTurns) chunks.list.pop_back();
    chunks.at = 0;
}

D3D12_SHADER_RESOURCE_VIEW_DESC RawView(uint64_t size) {
    D3D12_SHADER_RESOURCE_VIEW_DESC raw{};
    raw.Format = DXGI_FORMAT_R32_TYPELESS;
    raw.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    raw.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    raw.Buffer.NumElements = UINT(size / 4);
    raw.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    return raw;
}

// fenced draws: guest memory stays put until the fence passes
constexpr size_t kKeptUploads = 4096;

struct KeptVertices {
    const uint8_t* data = nullptr;
    uint64_t first = 0;
    uint64_t end = 0;
    uint64_t epoch = 0;
    uint64_t offset = 0;
    const uint8_t* tail = nullptr;
    // big streams kept across fences while unwritten
    const ID3D12Resource* chunk = nullptr;
    uint64_t frame = 0;
    bool watched = false;
    uint32_t pa = 0;
    uint32_t bytes = 0;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint32_t rewrites = 0;
};

constexpr uint64_t kWatchedStream = 256 << 10;

// streams read in place from physical memory
struct DirectStream {
    uint32_t pa = 0;
    uint32_t bytes = 0;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint64_t since = 0;
    uint32_t rewrites = 0;
    bool watched = false;
};
constexpr uint64_t kDirectFrames = 2;
constexpr uint32_t kDirectRewrites = 2;
constexpr uint64_t kPageRewrites = 8;  // the title fills such a page anew each frame
constexpr uint32_t kRewritesWatched = 4;

bool Unwritten(KeptVertices& k) {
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
void WatchKept(KeptVertices& k, const uint8_t* bytes, uint64_t size) {
    uint64_t at = uint64_t(bytes - mem::Base());
    uint32_t va = uint32_t(at);
    if (at != va || !mem::InPhysical(va)) return;  // the host's own bytes, or the title's elsewhere
    k.pa = va & (mem::kPhysicalSize - 1);
    k.bytes = uint32_t(size);
    k.writes_seen = mem::Writes();
    k.write_sum = mem::WriteSum(k.pa, k.bytes);
    k.watched = mem::Watch(k.pa, k.bytes);
}

struct KeptIndices {
    const uint8_t* data = nullptr;
    uint32_t count = 0;
    uint32_t format = 0;
    uint64_t epoch = 0;
    D3D12_GPU_VIRTUAL_ADDRESS gpu = 0;
    uint32_t min = 0;
    uint32_t max = 0;
};

size_t KeptSlot(const void* data, uint64_t a, uint64_t b) {
    uint64_t h = (uint64_t(reinterpret_cast<uintptr_t>(data)) + a * 31 + b) * 0x9E3779B97F4A7C15ull;
    return size_t(h >> 52) & (kKeptUploads - 1);
}

struct Query {
    uint64_t fence = 0;
    bool open = false;
    bool running = false;  // from the first of the title's draws
    float per_title = 1;  // host samples counted for each of the title's
    uint64_t counted = 0;  // of the parts before the last submit
};

const char* kResolveHlsl = R"(
cbuffer R : register(b0) {
    float4 src_rect;
    float4 opts;
    float4 ints;
    float4 mix[3];
#if FILTER
    float4 ramp[256];  // the display's lookup per channel in xyz, shown frames only
#endif
};
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2(id & 1, id >> 1);
    o.p = float4(t.x * 2 - 1, 1 - t.y * 2, 0, 1);
    o.uv = src_rect.xy + t * src_rect.zw;
    return o;
}
#if MS
Texture2DMS<float4> img : register(t0);
#else
Texture2D<float4> img : register(t0);
SamplerState ls : register(s0);
#endif
float4 ps(O i) : SV_Target {
    int2 at = int2(i.uv);
#if MS
    float4 c = 0;
    for (uint s = 0; s < uint(opts.x); s++) c += img.Load(at, s);
    c /= opts.x;
#elif FILTER
    float4 c = Shown(img, ls, i.uv);
    float3 at8 = saturate(c.rgb) * 255;
    uint3 lo = uint3(at8);
    uint3 hi = min(lo + 1, 255);
    float3 f = at8 - lo;
    c.r = lerp(ramp[lo.r].x, ramp[hi.r].x, f.r);
    c.g = lerp(ramp[lo.g].y, ramp[hi.g].y, f.g);
    c.b = lerp(ramp[lo.b].z, ramp[hi.b].z, f.b);
#else
    float4 c = img.Load(int3(at, 0));
#endif
    // depth, below 0 held as the title's, above reversed
    c = opts.y > 0 ? 1 - c.xxxx : opts.y < 0 ? c.xxxx : c;
    // a 20e4 depth texture keeps 20 mantissa bits, below 2^-14 steps of 2^-34; the console's copy cuts the rest
    float denormal = floor(c.x * 17179869184.0) / 17179869184.0;
    if (abs(opts.y) > 1) c = c.x < 0.00006103515625 ? denormal : asfloat(asuint(c.x) & 0xFFFFFFF8u);
    c.rgb *= opts.z != 0 ? opts.z : 1;
    c *= opts.w != 0 ? opts.w : 1;
    // integer texels: the raw value in the format's range, times the fetch's exponent adjust
    if (ints.z != 0) c = round(clamp(c, ints.x, ints.y)) * ints.z;
#if FILTER
    // a colour matrix on the frame's linear colour, FrameColour's rows
    float3x3 m = float3x3(mix[0].xyz, mix[1].xyz, mix[2].xyz);
    if (mix[0].w > 0) c.rgb = pow(saturate(mul(m, pow(saturate(c.rgb), 2.2))), 1 / 2.2);
#endif
    return c;
}
)";

// Blit: uvrect of src, filtered
const char* kBlitHlsl = R"(
cbuffer P : register(b1) { float4 uvrect; };
Texture2D<float4> img : register(t0);
SamplerState ls : register(s0);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float4 blit(O i) : SV_Target { return img.SampleLevel(ls, i.uv, 0); }
)";

uint64_t ResolvedKey(uint32_t base, uint64_t key) { return uint64_t(base) | key << 32; }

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
    uint32_t pipelines = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last = start;
    double worst_ms = 0;
};
Perf g_perf;

void LogPerf() {
    Perf& p = g_perf;
    p.frames++;
    auto now = std::chrono::steady_clock::now();
    p.worst_ms = std::max(p.worst_ms, std::chrono::duration<double, std::milli>(now - p.last).count());
    p.last = now;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - p.start).count();
    if (secs < 1) return;
    double n = p.frames;
    constexpr double kMb = 1048576.0;
    LOGR("perf: %.1f fps, %.2f ms/frame, worst %.1f ms | per frame %.0f draws, %.1f resolves, %.1f clears, %.1f texture uploads "
         "%.2f MB, %.2f MB upload ring | %u shaders, %u pipelines made",
         n / secs, secs * 1000 / n, p.worst_ms, p.draws / n, p.resolves / n, p.clears / n, p.tex_uploads / n,
         p.tex_bytes / n / kMb, p.upload_bytes / n / kMb, p.shaders, p.pipelines);
    p = Perf{};
    p.last = now;
}

constexpr uint32_t kBmpHeaderBytes = 54;
constexpr uint32_t kBmpInfoBytes = 40;

void WriteBmp(const std::filesystem::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& bgra) {
    uint8_t hd[kBmpHeaderBytes] = {'B', 'M'};
    auto put = [&](int at, uint32_t v) { std::memcpy(hd + at, &v, 4); };
    put(2, kBmpHeaderBytes + uint32_t(bgra.size()));
    put(10, kBmpHeaderBytes);
    put(14, kBmpInfoBytes);
    put(18, w);
    put(22, uint32_t(-int32_t(h)));
    hd[26] = 1;
    hd[28] = 32;
    put(34, uint32_t(bgra.size()));
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(hd), kBmpHeaderBytes);
    f.write(reinterpret_cast<const char*>(bgra.data()), std::streamsize(bgra.size()));
}

// jobs on the workers: Run with the caller, or Start then Wait
class WorkPool {
public:
    WorkPool() {
        uint32_t workers = std::max(2u, kernel::HostCoreCount()) - 1;
        // raised like the render thread
        for (uint32_t i = 0; i < workers; i++) threads_.emplace_back([this] {
            kernel::RaiseFrameThread();
            Work();
        });
    }
    ~WorkPool() {
        {
            std::lock_guard lock(lock_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    size_t Threads() const { return threads_.size() + 1; }

    void Run(size_t count, const std::function<void(size_t)>& job) {
        Start(count, job);
        Wait();
    }
    void Start(size_t count, const std::function<void(size_t)>& job) {
        Wait();
        if (!count) return;
        size_t wake = std::min(count, threads_.size());
        {
            std::lock_guard lock(lock_);
            job_ = &job;
            count_ = count;
            next_ = 0;
            tickets_ = wake;
            busy_ = wake;
        }
        for (size_t i = 0; i < wake; i++) wake_.notify_one();
    }
    void Wait() {
        if (job_) Take();
        std::unique_lock lock(lock_);
        busy_ -= tickets_;
        tickets_ = 0;
        done_.wait(lock, [&] { return busy_ == 0; });
        job_ = nullptr;
    }

private:
    void Take() {
        for (size_t i = next_++; i < count_; i = next_++) (*job_)(i);
    }

    void Work() {
        for (;;) {
            {
                std::unique_lock lock(lock_);
                wake_.wait(lock, [&] { return stop_ || tickets_ > 0; });
                if (stop_) return;
                tickets_--;
            }
            Take();
            std::lock_guard lock(lock_);
            if (--busy_ == 0) done_.notify_one();
        }
    }

    std::vector<std::thread> threads_;
    std::mutex lock_;
    std::condition_variable wake_;
    std::condition_variable done_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t count_ = 0;
    std::atomic<size_t> next_ = 0;
    size_t tickets_ = 0;
    size_t busy_ = 0;
    bool stop_ = false;
};

struct ViewKey {
    const Texture* tex = nullptr;
    uint32_t dimension = 0;
    uint32_t mapping = 0;
    uint32_t fits = 0;
    uint32_t unused = 0;
    bool operator==(const ViewKey&) const = default;
};

struct ViewKeyHash {
    size_t operator()(const ViewKey& k) const { return size_t(Hash64(&k, sizeof(k))); }
};

struct FetchHash {
    size_t operator()(const std::array<uint32_t, 6>& f) const { return size_t(Hash64(f.data(), sizeof(f))); }
};

class D3D12Backend final : public Backend, public PassContext {
public:
    ~D3D12Backend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Adopt(Shader& s, const std::string& hlsl) override;
    void Draw(const State& s, const DrawArgs& a) override;
    bool BatchesDraws() const override { return !hooks_ && !cap_ && !open_queries_; }
    void DrawBatch(size_t count, const DrawSource& get, const DrawFinish& finish) override;
    void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
               const Rect* rect) override;
    void Resolve(const State& s, const ResolveArgs& r) override;
    void Copy(const CopyArgs& c) override;
    void ReadExports(uint32_t base) override;
    void HookCommand(const State& s, uint32_t id, const float* p, uint32_t n) override;
    void Present(const uint32_t front[6]) override;
    void BeginQuery(uint32_t query) override;
    void EndQuery(uint32_t query) override;
    bool QueryResult(uint32_t query, uint32_t& samples) override;
    bool Lost() override { return lost_.load(std::memory_order_relaxed); }

    // RenderContext
    app::Renderer Api() const override { return app::Renderer::D3D12; }
    Picture* MakePicture(uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* pixels = nullptr,
                         uint32_t pitch = 0) override;
    void ReleasePicture(Picture* p) override;
    TargetBase* FindTarget(const Edram& e, bool depth) override {
        return FindTargetIn(targets_, *hooks_, e, depth);
    }
    Picture* FindResolve(uint32_t address, uint64_t key = 0) override;
    bool RunPass(const PassInfo& p, Picture& out) override;
    bool RunPass(const PassInfo& p, TargetBase& out) override;
    std::string PixelHlsl() override;
    bool Redraw(const std::string& pixel_hlsl, Picture& out) override;
    bool ReadTexel(Picture& p, uint32_t x, uint32_t y, void* texel) override;
    void Capture(TargetBase& t, const char* tag) override;
    float Scale() const override { return scale_; }
    void GuestSize(uint32_t& w, uint32_t& h) const override {
        w = guest_w_;
        h = guest_h_;
    }
    uint64_t Presents() const override { return presents_; }

private:
    bool CreateDevice();
    bool CreateSwapChain();
    void CreateHeaps();
    bool CreateRootSignature();
    void CreateFrames();
    void LoadPipelines();
    std::vector<BuiltPipeline> ListPipelines(const Recipes::Set& set, const PipelineBlobs& blobs, float scale,
                                             uint32_t msaa);
    static PipelineKey KeyOf(const RecipeState& r, float scale, uint32_t msaa);
    void PrepareAhead(float scale, uint32_t msaa_set);
    void ApplySettings();
    void WriteBlob(uint64_t key, const D3D12_CACHED_PIPELINE_STATE& blob);
    void StorePipeline(const PipelineKey& k, ID3D12PipelineState* pso);

    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want);
    void Release(ComPtr<ID3D12Resource> r) { CurrentFrame().garbage.push_back(std::move(r)); }
    void Free(ComPtr<ID3D12Resource>& r);
    void FreeGarbage(Frame& f);
    void Unbind();
    void UnbindDraw();
    void Begin();
    void Submit(bool wait);
    void Kick();
    void RunQueries(const Target& tested);
    void StopQuery(uint32_t q);
    bool ReadQuery(uint32_t q, uint64_t& count);
    void PauseQueries();
    void ResumeQueries();
    void WaitFence(uint64_t value);
    uint64_t RingRoom(uint64_t size, uint64_t align);
    Alloc Upload(uint64_t size, uint64_t align);
    Alloc UploadTexels(uint64_t size);
    D3D12_GPU_VIRTUAL_ADDRESS UploadConstants(const void* data, uint32_t size);
    D3D12_GPU_VIRTUAL_ADDRESS HeldConstants(uint32_t root, const void* data, uint32_t size);
    uint32_t AllocViews(uint32_t n);
    D3D12_CPU_DESCRIPTOR_HANDLE ViewCpu(uint32_t i) const;
    D3D12_GPU_DESCRIPTOR_HANDLE ViewGuest(uint32_t i) const;
    D3D12_CPU_DESCRIPTOR_HANDLE Rtv(uint32_t i) const;
    D3D12_CPU_DESCRIPTOR_HANDLE CopyView(uint32_t i) const;
    D3D12_CPU_DESCRIPTOR_HANDLE TextureView(uint32_t i) const;
    D3D12_CPU_DESCRIPTOR_HANDLE Dsv(uint32_t i) const;

    uint32_t TargetHeight(const State& s) const;
    Target* EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height, bool title = false);
    ComPtr<ID3D12Resource> PlaceIn(std::list<SharedHeap>& heaps, D3D12_HEAP_FLAGS kind, uint64_t heap_bytes,
                                   const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state,
                                   const D3D12_CLEAR_VALUE* clear);
    ComPtr<ID3D12Resource> PlaceTarget(const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state,
                                       const D3D12_CLEAR_VALUE* clear);
    void DropTargets();
    Target* ColorTarget(const State& s, uint32_t i, uint32_t height, bool tested = false);
    Target* DepthTarget(const State& s, uint32_t height, bool title = false);
    uint32_t SpanTiles(const Target& t) const;
    void ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil, const D3D12_RECT* rects,
                     uint32_t count);
    void ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil);
    void ApplySpanClear(Target& t);

    Variant* EnsureVariant(Shader* s, const ShaderOptions& opt);
    Variant* FindVariant(Shader* s, const ShaderOptions& opt);
    void Build(Variant& v, std::string hlsl, const wchar_t* profile);
    struct Bound;
    // drawn: the title's draw, recorded for the next start
    struct Drawn {
        const State* state;
        const Bound* bound;
    };
    ID3D12PipelineState* EnsurePipeline(const PipelineKey& k, const Variant& vs, const Variant* ps, Drawn drawn);
    ID3D12PipelineState* FindPipeline(const PipelineKey& k, const Variant& vs, const Variant* ps, Drawn drawn);
    ComPtr<ID3D12PipelineState> MakePipeline(BuiltPipeline& b) const;
    void TakeBuilt();
    bool Async() const { return app::Get().async_shaders && !cap_; }
    void FillPipelineDesc(const PipelineKey& k, D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const;
    HRESULT CreatePipeline(const PipelineKey& k, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d,
                           ComPtr<ID3D12PipelineState>& out) const;
    ID3D12PipelineState* EnsureResolvePipeline(DXGI_FORMAT rtv, bool ms, bool filter = false);
    uint32_t Samples(uint32_t want);
    uint32_t HostSamples(uint32_t title) const { return title > 1 ? msaa_ : title; }

    Resolved* FindResolved(const xenos::TextureFetch& t, const TextureBinding& b, ShaderStage stage, uint32_t slot);
    void TexFlags(const State& s, const ShaderInfo& info, ShaderStage stage, uint8_t flags[32]);
    Shown FillTextureView(const TextureBinding& b, const uint32_t fetch[6], D3D12_CPU_DESCRIPTOR_HANDLE at,
                          ShaderStage stage, uint32_t slot);
    uint32_t MakeTextureView(const ViewKey& key, const D3D12_SHADER_RESOURCE_VIEW_DESC& v);
    Texture* EnsureTexture(const xenos::TextureFetch& t);
    ComPtr<ID3D12Resource> PlaceTexture(const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state);
    Texture* FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t);
    void HashAhead();
    uint64_t NextHash(Texture& tex);
    void CheckBytes(Texture& tex, const xenos::TextureFetch& t);
    void UploadTexture(Texture& tex, const xenos::TextureFetch& t);
    void UploadRows(ID3D12Resource* res, uint32_t sub, const std::vector<uint8_t>& rows, uint32_t pitch);
    void LatchPackKey(Texture& tex, const xenos::TextureFetch& t);
    void LatchPackImage(Texture& tex);
    void CreatePackTexture(Texture& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    D3D12_SAMPLER_DESC SamplerDesc(const TextureBinding& b, const uint32_t fetch[6]) const;
    void NextSamplerHeap();
    uint32_t SamplerRun(const D3D12_SAMPLER_DESC* descs, uint32_t n);
    D3D12_GPU_DESCRIPTOR_HANDLE SamplerTable(uint32_t first) const;
    D3D12_GPU_DESCRIPTOR_HANDLE LinearSamplers();
    uint32_t BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t first, uint32_t slots,
                          uint32_t* samplers, bool& made);
    void NullViews(uint32_t first, uint32_t count);
    void FetchOptions(const State& s, const ShaderInfo& info, uint32_t side, ShaderOptions& o);
    void OpenGuestMemory();
    bool DirectStreams(const DrawArgs& a, const ShaderInfo& vs);
    void BindViews(const State& s, const ShaderInfo& vs, const ShaderInfo& ps);

    struct Bound {
        uint32_t w = 0;
        uint32_t h = 0;
        float scale = 1;
        Target* rt = nullptr;
        Target* ds = nullptr;
        Target* color[4] = {};  // each colour target bound
    };
    bool BindTargets(const State& s, const ShaderInfo& ps, PipelineKey& k, Bound& b);
    static void Flag(const Bound& b, bool Target::*flag);
    void LeaveOut(const State& s);
    void FillDrawConstants(const State& s, const Bound& b, DrawConstants& c) const;
    Rect GuestScissor(const State& s, uint32_t w, uint32_t h) const;
    D3D12_RECT HostRect(const Rect& r, float scale) const;
    bool UploadIndices(const DrawArgs& a, D3D12_PRIMITIVE_TOPOLOGY& topo, uint32_t& count, uint32_t& min,
                       uint32_t& max);
    bool UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max);
    bool MakeStillBuffer();
    StillDraw PlaceStill(const DrawArgs& a, const ShaderInfo& vs);
    void StoreStill(uint32_t at, const void* bytes, uint32_t size);
    void RunStillStores();
    bool StillIndices(uint32_t& count, uint32_t& min, uint32_t& max);
    D3D12_GPU_VIRTUAL_ADDRESS UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
    void BindConstants(const State& s, D3D12_GPU_VIRTUAL_ADDRESS fetch, DrawConstants& c, const Target* rt,
                       uint32_t blend);
    void BindFloats(uint32_t root, const uint8_t* be, const uint64_t (&read)[2]);
    void FillKeyStates(const State& s, float scale, PipelineKey& k) const;

    void ResizeSwap();
    void SetGamma(const uint16_t* ramp) override {
        for (uint32_t c = 0; c < 3; c++)
            for (uint32_t i = 0; i < 256; i++) gamma_[i * 4 + c] = float(ramp[c * 256 + i]) / 65535;
    }
    bool ResizeBackBuffers(uint32_t w, uint32_t h, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE space);
    bool EnsureOutTargets();
    void BlitToSwap(ID3D12Resource* src, D3D12_RESOURCE_STATES& state, DXGI_FORMAT fmt, UINT mapping, float w,
                    float h, DXGI_FORMAT rtv);
    const Pic* HookedFrame(const xenos::TextureFetch& t);
    void DrawFront(const xenos::TextureFetch& t, const Pic* shown, DXGI_FORMAT rtv);
    void RenderUi();
    void PresentHdr(const xenos::TextureFetch& t, const Pic* shown, D3D12_CPU_DESCRIPTOR_HANDLE bb);
    void ShowFrame(const xenos::TextureFetch& t);
    void SaveSwap(ID3D12Resource* bb, D3D12_RESOURCE_STATES& state);
    void CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r);
    void LatchCpuRead(const uint32_t fetch[6]);
    void ReadBackResolve(CpuRead& read, Resolved& from);
    Resolved* ShrinkForRead(CpuRead& read, Resolved& from);
    void LandCpuReads();
    D3D12_GPU_VIRTUAL_ADDRESS ExportBuffer(const State& s);
    Resolved& EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                             uint32_t faces = 1, uint32_t levels = 1);
    void DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it);
    void DropResolved(uint32_t base);
    void ReleaseUnused();
    void CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst);

    ID3D12PipelineState* EnsurePassPipeline(const PassInfo& p, DXGI_FORMAT rtv, uint32_t samples = 1);
    void FullScreen(ID3D12PipelineState* pso, uint32_t views, const void* constants, size_t bytes);
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], DXGI_FORMAT rtv);
    bool DrawPass(const PassInfo& p, D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                  uint32_t samples);
    Picture* Lend(TargetBase& t, bool stencil) override;
    void FillPicture(Pic& p, const void* pixels, uint32_t pitch);
    void ReleasePictures();
    void ResetHooks();

    // F3 capture
    void StartCapture();
    void FinishCapture(const xenos::TextureFetch& front);
    bool CapStep(Target* rt);
    void CapSave(ID3D12Resource* res, D3D12_RESOURCE_STATES& state, DXGI_FORMAT view, uint32_t samples, bool depth,
                 uint32_t w, uint32_t h, float mul, const std::string& name);
    void CapSave(Target& t, const std::string& name, float mul);
    void CapRaw(Resolved& r, const std::string& name);
    bool CapQuery();
    void CapCounts();
    void CapState(const State& s);
    void CapFetch(const uint32_t fetch[6], const xenos::TextureFetch& t);
    void CapShader(const Shader* sh, const ShaderOptions& opt, uint64_t key);
    void CapConstants(const char* stage, const uint8_t* be, const ShaderInfo& info);
    void CapStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
    FILE* cap_ = nullptr;
    ComPtr<ID3D12QueryHeap> cap_heap_;
    ComPtr<ID3D12Resource> cap_passed_;
    std::vector<uint32_t> cap_counted_;  // the step of each query of cap_heap_ the capture used
    std::unordered_set<uint64_t> cap_shaders_;
    std::filesystem::path cap_dir_;
    uint32_t cap_i_ = 0;
    Target* cap_rt_ = nullptr;
    Target* cap_ds_ = nullptr;  // the depth target of the frame's last draw

    ComPtr<IDXGIFactory4> factory_;
    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12Device2> bounds_dev_;  // null without depth bounds
    // physical memory as a GPU buffer (OpenGuestMemory)
    ComPtr<ID3D12Heap> guest_heap_;
    StillBuffers still_;
    std::vector<StillDraw> batch_still_;
    ComPtr<ID3D12Resource> still_buffer_;
    ComPtr<ID3D12GraphicsCommandList> still_list_;  // runs before the draws recorded so far
    bool still_failed_ = false;
    bool still_open_ = false;
    ComPtr<ID3D12Resource> guest_buf_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<IDXGISwapChain3> swap_;
    ComPtr<ID3D12Resource> bb_[kFrames];
    ComPtr<ID3D12DescriptorHeap> view_heap_, sampler_heap_, rtv_heap_, dsv_heap_, ui_heap_;
    uint32_t view_inc_ = 0, sampler_inc_ = 0, rtv_inc_ = 0, dsv_inc_ = 0;
    ComPtr<ID3D12DescriptorHeap> copy_heap_;
    ComPtr<ID3D12DescriptorHeap> texture_view_heap_;
    std::unordered_map<ViewKey, uint32_t, ViewKeyHash> texture_views_;
    uint32_t texture_view_resets_ = 0;
    std::vector<uint32_t> free_rtv_, free_dsv_;
    ComPtr<ID3D12RootSignature> root_;
    ComPtr<ID3D12Fence> fence_;
    std::shared_ptr<latency::FrameFence> latency_fence_;
    HANDLE event_ = nullptr;
    bool started_ = false;
    bool present_failed_ = false;
    std::atomic<bool> lost_{false};
    uint64_t fence_value_ = 0;
    // outlives the resources placed in them
    std::list<SharedHeap> target_heaps_;
    std::list<SharedHeap> texture_heaps_;
    std::unordered_map<ID3D12Resource*, Place> placed_;
    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    uint64_t presents_ = 0;
    uint64_t resolves_ = 0;  // so far
    bool tearing_ = false;
    bool barycentrics_ = false;  // SV_Barycentrics, for ShaderOptions::barycentrics
    uint32_t swap_w_ = 0, swap_h_ = 0;
    // HDR10 output
    HdrDisplay hdr_;
    bool hdr_want_ = false;
    bool hdr_out_ = false;
    ComPtr<ID3D12Resource> out_[kOutTargets];
    D3D12_RESOURCE_STATES out_state_[kOutTargets] = {};
    uint32_t out_w_ = 0, out_h_ = 0;
    uint32_t guest_w_ = 0, guest_h_ = 0;
    float scale_ = 1;
    uint32_t msaa_ = 1;
    uint32_t msaa_set_ = 0;
    RenderHooks* hooks_ = nullptr;
    HookedConstants hooked_constants_;
    std::vector<std::unique_ptr<Pic>> pictures_;  // MakePicture's
    std::deque<Pic> lent_;                        // until the present
    // what Drawn is about; none once a pass ran
    struct LastDraw {
        const State* state = nullptr;
        const PipelineKey* key = nullptr;
        const Variant* vs = nullptr;
        const ShaderOptions* ps_opt = nullptr;
        const TargetBase* bound = nullptr;
        uint32_t count = 0;
    } last_draw_;

    std::unordered_map<uint64_t, Target> targets_;
    ShrunkTargets shrunk_;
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
    std::unordered_map<std::array<uint32_t, 6>, Texture*, FetchHash> frame_textures_;
    std::vector<Texture*> hash_ahead_;
    std::function<void(size_t)> hash_job_ = [this](size_t i) { TakeHash(*hash_ahead_[i]); };
    WorkPool pool_;
    std::unordered_map<uint64_t, Resolved> resolved_;
    std::unordered_multimap<uint64_t, Resolved> spare_resolved_;
    std::unordered_map<uint32_t, CpuRead> cpu_reads_;
    std::mutex exports_lock_;  // the next two, as lanes draw side by side
    std::unordered_map<uint32_t, Exports> exports_;
    std::vector<ComPtr<ID3D12Resource>> outgrown_exports_;
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> pass_pipelines_;
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> pipelines_;
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> resolve_pipelines_;
    // identity until the device sends one
    float gamma_[256 * 4] = {};
    std::unordered_map<uint64_t, uint32_t> sampler_sets_;
    uint32_t samplers_used_ = 0;
    ComPtr<ID3D12DescriptorHeap> sampler_heaps_[kSamplerHeaps];
    uint64_t sampler_fences_[kSamplerHeaps] = {};
    uint32_t sampler_at_ = 0;
    uint32_t sampler_switches_ = 0;
    struct PreparedSlot {
        const TextureBinding* binding = nullptr;
        uint32_t fetch[6] = {};
        uint32_t heap = 0;
        ID3D12Resource* res = nullptr;
        D3D12_RESOURCE_STATES* state = nullptr;
    };
    PreparedSlot prepared_[2][kPsTextures];
    std::array<uint32_t, 11> prepared_targets_{};
    bool targets_prepared_ = false;
    const uint8_t* prepared_fetch_ = nullptr;
    const Shader* prepared_vs_ = nullptr;
    const Shader* prepared_ps_ = nullptr;
    struct PreparedKey {
        uint32_t fetch[6] = {};
        const TextureBinding* binding = nullptr;
        uint32_t slot = 0;
        uint32_t unused = 0;
        bool operator==(const PreparedKey&) const = default;
    };
    // open addressed, emptied per batch: no allocation
    struct PreparedEntry {
        PreparedKey key;
        PreparedSlot slot;
        uint32_t generation = 0;
    };
    static constexpr size_t kPreparedEntries = 1 << 14;
    std::vector<PreparedEntry> prepared_batch_ = std::vector<PreparedEntry>(kPreparedEntries);
    uint32_t prepared_generation_ = 1;
    PreparedEntry* FindPrepared(const PreparedKey& k, bool& added);
    void ClearPrepared();
    std::ofstream pipeline_cache_;
    std::unordered_set<uint64_t> stored_;  // in that file
    std::mutex pipeline_cache_lock_;
    std::shared_ptr<PipelinesAhead> ahead_;  // null when the settings are applied
    std::unordered_set<uint64_t> building_;
    std::vector<BuiltPipeline> built_;
    std::mutex built_lock_;
    std::atomic<bool> built_ready_{false};

    struct Binds {
        bool valid = false;
        TargetViews targets;
        D3D12_VIEWPORT viewport{};
        D3D12_RECT scissor{};
        float blend[4] = {};
        uint32_t stencil_ref = 0;
        ID3D12PipelineState* pso = nullptr;
        D3D12_PRIMITIVE_TOPOLOGY topology{};
        UINT64 roots[kRootCount] = {};
        struct Stage {
            const ShaderInfo* info = nullptr;
            uint32_t aniso = 0;
            uint32_t fetch[kPsTextures][6] = {};
            uint32_t table = 0;
            uint32_t samplers[kPsTextures] = {};
            ResolveShift resolves;
            bool direct = false;
            bool still = false;
            const uint8_t* bank = nullptr;
        } stages[2];
    };
    struct Table {
        const ShaderInfo* info;
        uint32_t aniso;
        uint32_t fetch[kPsTextures][6];
        uint32_t table;
        uint32_t samplers[kPsTextures];
        Shown shown[kPsTextures];
        ResolveShift resolves;
        bool direct;
        bool still;
    };
    template <class T>
    bool Latch(T& last, const T& now) {
        bool same = L().binds.valid && std::memcmp(&last, &now, sizeof(T)) == 0;
        std::memcpy(&last, &now, sizeof(T));
        return !same;
    }

    // recording thread: own command list, ring and descriptors
    struct Lane {
        ComPtr<ID3D12GraphicsCommandList> cl;
        ComPtr<ID3D12GraphicsCommandList1> bounds_cl;  // cl, null without depth bounds
        VolumeCut cut;
        ComPtr<ID3D12CommandAllocator> allocs[kFrames];
        UploadChunks rings[kFrames];
        uint64_t chunk_size = kUploadChunk;
        uint64_t unbinds = 0;
        Binds binds;
        std::unordered_map<uint64_t, Table> tables[2];
        uint8_t const_last[kRootCount][kConstBytes] = {};
        D3D12_GPU_VIRTUAL_ADDRESS const_gpu[kRootCount] = {};
        uint32_t const_size[kRootCount] = {};
        uint64_t const_held[kRootCount][2] = {};
        const uint8_t* const_bank[2] = {};
        const uint8_t* flow_bools = nullptr;
        const uint8_t* flow_loops = nullptr;
        PipelineKey last_key;
        ID3D12PipelineState* last_pso = nullptr;
        std::unordered_map<uint64_t, ID3D12PipelineState*> pipelines;
        std::unordered_map<uint64_t, uint32_t> sampler_sets;
        uint32_t sampler_switches = 0;
        std::unordered_map<uint64_t, Variant*> kept_variants;
        std::unordered_map<ViewKey, uint32_t, ViewKeyHash> texture_views;
        uint32_t view_resets = 0;
        uint32_t rt_bound = 0;
        struct FetchOpts {
            const ShaderInfo* info = nullptr;
            uint32_t fetch[32][6];
            bool flat[32];
            bool deep[32];
            int8_t exp_adjust[32];
            uint8_t exp_mask[32];
            uint8_t gamma[32];
        } fetch_opts[2];
        struct LastVariant {
            Shader* shader = nullptr;
            ShaderOptions opt;
            Variant* variant = nullptr;
        } variants[2];
        uint32_t draw_samplers[2][kPsTextures] = {};
        ResolveShift draw_resolves[2];
        std::vector<uint32_t> index_src;
        std::vector<uint32_t> index_out;
        std::vector<VertexFetchConstant> stream_consts;
        std::vector<std::pair<std::pair<const uint8_t*, uint32_t>, uint32_t>> stream_copies;
        std::vector<KeptVertices> kept_vertices = std::vector<KeptVertices>(kKeptUploads);
        std::unordered_map<const uint8_t*, DirectStream> direct_streams;
        bool direct = false;
        std::vector<KeptIndices> kept_indices = std::vector<KeptIndices>(kKeptUploads);
        uint64_t upload_epoch = 1;
        ID3D12Resource* vertex_chunk = nullptr;
        StillDraw still;
        uint64_t draw_fences = 0;
    };
    static thread_local Lane* t_lane_;
    static std::vector<std::unique_ptr<Lane>> MakeLanes();
    std::vector<std::unique_ptr<Lane>> lanes_ = MakeLanes();
    uint64_t unbinds_ = 0;
    bool resolved_changed_ = false;
    std::vector<std::pair<const State*, const DrawArgs*>> batch_;
    std::atomic<uint32_t> views_used_[kFrames] = {};  // of each frame's descriptors, by every lane
    std::shared_mutex shared_lock_;
    WorkPool lane_pool_;
    Lane& L() const { return t_lane_ ? *t_lane_ : *lanes_[0]; }
    bool OnRenderThread() const { return !t_lane_; }
    UploadChunks& LaneRing() const { return L().rings[frame_ % kFrames]; }
    void Rebind();
    void RecycleLanes();
    void Prepare(const State& s);
    void PrepareTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots);
    void RecordLane(Lane& lane, size_t base, size_t first, size_t end, const DrawFinish& finish);
    size_t DrawOnLanes(size_t first, size_t left, const DrawSource& get, const DrawFinish& finish);


    ComPtr<ID3D12QueryHeap> query_heap_;
    ComPtr<ID3D12Resource> query_read_;
    Query queries_[kQueryCount];
    uint32_t open_queries_ = 0;  // queries within one command list keep batches whole

    std::chrono::steady_clock::time_point fps_start_ = std::chrono::steady_clock::now();
    uint32_t fps_frames_ = 0;
    double fps_ = 0;

};

std::shared_mutex g_d3d12_lock;
D3D12Backend* g_d3d12 = nullptr;

D3D12Backend::~D3D12Backend() {
    {
        std::unique_lock lock(g_d3d12_lock);
        if (g_d3d12 == this) g_d3d12 = nullptr;
    }
    if (started_) {
        Submit(true);
        ImGui_ImplDX12_Shutdown();
    }
    if (event_) CloseHandle(event_);
}

bool D3D12Backend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
    if (!CreateDevice() || !CreateSwapChain()) return false;
    CreateHeaps();
    if (!CreateRootSignature()) return false;
    CreateFrames();
    scale_ = app::RenderScale(guest_h_);
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    LoadPipelines();
    ImGui_ImplDX12_Init(dev_.Get(), kFrames, kSwapFormat, ui_heap_.Get(),
                        ui_heap_->GetCPUDescriptorHandleForHeapStart(), ui_heap_->GetGPUDescriptorHandleForHeapStart());
    Begin();
    hooks_ = g_render_hooks.get();
    if (hooks_) {
        hooks_->Settings();
        hooks_->Reset(*this);
    }
    LOGR("D3D12: %ux%u title, %ux%u window, render scale %.3f", width, height, swap_w_, swap_h_, scale_);
    started_ = true;
    std::unique_lock lock(g_d3d12_lock);
    g_d3d12 = this;
    return true;
}

bool D3D12Backend::CreateDevice() {
    if (diag::kDebug && GetEnvironmentVariableW(L"XEX_D3D12_DEBUG", nullptr, 0)) {
        ComPtr<ID3D12Debug> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    }
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)))) return false;
    // dedicated GPU first on hybrid laptops
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory_.As(&f6))) {
        f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    }
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_))) &&
        FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) {
        LOGE("D3D12: no device");
        return false;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) adapter->GetDesc1(&ad);
    LOGR("D3D12 adapter: %ls", adapter ? ad.Description : L"default");
    OpenGuestMemory();
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_));
    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear;
    D3D12_FEATURE_DATA_D3D12_OPTIONS2 o2{};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &o2, sizeof(o2)))) {
        if (o2.DepthBoundsTestSupported) dev_.As(&bounds_dev_);
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3{};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &o3, sizeof(o3)))) {
        // older Proton breaks these and AMD's driver crashes
        barycentrics_ = kBarycentrics && o3.BarycentricsSupported && !app::OnWine();
    }
    return true;
}

bool D3D12Backend::CreateSwapChain() {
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
    ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
        LOGE("D3D12: no swap chain");
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    sc1.As(&swap_);
    for (int i = 0; i < kFrames; i++) swap_->GetBuffer(i, IID_PPV_ARGS(&bb_[i]));
    return true;
}

void D3D12Backend::CreateHeaps() {
    auto make = [&](D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible, ComPtr<ID3D12DescriptorHeap>& out) {
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = t;
        hd.NumDescriptors = n;
        hd.Flags = visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&out));
        return dev_->GetDescriptorHandleIncrementSize(t);
    };
    view_inc_ = make(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kViewsPerFrame * kFrames, true, view_heap_);
    for (auto& heap : sampler_heaps_) {
        sampler_inc_ = make(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, kSamplerCount, true, heap);
    }
    sampler_heap_ = sampler_heaps_[0];
    // every slot holds a sampler: draws index the whole heap
    D3D12_SAMPLER_DESC fill{};
    fill.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    fill.AddressU = fill.AddressV = fill.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    fill.MaxLOD = D3D12_FLOAT32_MAX;
    for (auto& heap : sampler_heaps_) {
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
        for (uint32_t i = 0; i < kSamplerCount; i++) dev_->CreateSampler(&fill, {cpu.ptr + SIZE_T(i) * sampler_inc_});
    }
    rtv_inc_ = make(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kOutRtv + kOutTargets, false, rtv_heap_);
    dsv_inc_ = make(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDsvCount, false, dsv_heap_);
    make(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true, ui_heap_);
    make(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kPsTextures + kFrames, false, copy_heap_);
    make(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kTextureViews, false, texture_view_heap_);
    D3D12_SHADER_RESOURCE_VIEW_DESC nv{};
    nv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    nv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    nv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    nv.Texture2D.MipLevels = 1;
    for (uint32_t i = 0; i < kPsTextures; i++) dev_->CreateShaderResourceView(nullptr, &nv, CopyView(i));
    for (uint32_t i = kRtvCount; i-- > 0;) free_rtv_.push_back(i);
    for (uint32_t i = kDsvCount; i-- > 0;) free_dsv_.push_back(i);
    for (int i = 0; i < kFrames; i++) dev_->CreateRenderTargetView(bb_[i].Get(), nullptr, Rtv(kRtvCount + i));
    D3D12_RENDER_TARGET_VIEW_DESC null{};
    null.Format = kNullRtvFormat;
    null.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    dev_->CreateRenderTargetView(nullptr, &null, Rtv(kNullRtv));
}

// b0-b3 root CBVs, then texture and sampler tables per stage
bool D3D12Backend::CreateRootSignature() {
    D3D12_DESCRIPTOR_RANGE vs_views[2] = {};
    vs_views[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    vs_views[0].NumDescriptors = 1;
    vs_views[0].RegisterSpace = 1;
    vs_views[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    vs_views[1].NumDescriptors = kVsTextures;
    vs_views[1].OffsetInDescriptorsFromTableStart = 1;
    D3D12_DESCRIPTOR_RANGE ps_views{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kPsTextures, 0, 0, 0};
    D3D12_DESCRIPTOR_RANGE vs_samplers{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kVsTextures, 0, 0, 0};
    D3D12_DESCRIPTOR_RANGE ps_samplers{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kPsTextures, 0, 0, 0};
    D3D12_DESCRIPTOR_RANGE heap_samplers{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kSamplerCount, 0, 1, 0};

    D3D12_ROOT_PARAMETER p[kRootCount] = {};
    auto cbv = [&](uint32_t i, uint32_t reg, D3D12_SHADER_VISIBILITY vis) {
        p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        p[i].Descriptor.ShaderRegister = reg;
        p[i].ShaderVisibility = vis;
    };
    auto table = [&](uint32_t i, const D3D12_DESCRIPTOR_RANGE* r, uint32_t n, D3D12_SHADER_VISIBILITY vis) {
        p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[i].DescriptorTable.NumDescriptorRanges = n;
        p[i].DescriptorTable.pDescriptorRanges = r;
        p[i].ShaderVisibility = vis;
    };
    cbv(kRootVsConsts, 0, D3D12_SHADER_VISIBILITY_VERTEX);
    cbv(kRootPsConsts, 0, D3D12_SHADER_VISIBILITY_PIXEL);
    cbv(kRootFlow, 1, D3D12_SHADER_VISIBILITY_ALL);
    cbv(kRootDraw, 2, D3D12_SHADER_VISIBILITY_ALL);
    cbv(kRootFetch, 3, D3D12_SHADER_VISIBILITY_VERTEX);
    table(kRootVsViews, vs_views, 2, D3D12_SHADER_VISIBILITY_VERTEX);
    table(kRootPsViews, &ps_views, 1, D3D12_SHADER_VISIBILITY_PIXEL);
    table(kRootVsSamplers, &vs_samplers, 1, D3D12_SHADER_VISIBILITY_VERTEX);
    table(kRootPsSamplers, &ps_samplers, 1, D3D12_SHADER_VISIBILITY_PIXEL);
    table(kRootSamplerHeap, &heap_samplers, 1, D3D12_SHADER_VISIBILITY_ALL);
    p[kRootExports].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p[kRootExports].Descriptor.RegisterSpace = 3;
    p[kRootExports].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = kRootCount;
    rsd.pParameters = p;
    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) {
        LOGE("D3D12: root signature: %s", err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        return false;
    }
    return SUCCEEDED(dev_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                               IID_PPV_ARGS(&root_)));
}

void D3D12Backend::CreateFrames() {
    for (int i = 0; i < kFrames; i++) {
        Frame& f = frames_[i];
        dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.alloc));
        dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.still_alloc));
        UploadChunks& ring = lanes_[0]->rings[i];
        ring.list.push_back(MakeChunk(dev_.Get(), kUploadChunk));
        D3D12_SHADER_RESOURCE_VIEW_DESC raw = RawView(ring.list[0].size);
        dev_->CreateShaderResourceView(ring.list[0].res.Get(), &raw, CopyView(kPsTextures + i));
    }
    dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_));
    latency_fence_ = std::make_shared<FenceWaiter>(fence_);
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, frames_[0].alloc.Get(), nullptr, IID_PPV_ARGS(&L().cl));
    dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, frames_[0].still_alloc.Get(), nullptr,
                            IID_PPV_ARGS(&still_list_));
    still_list_->Close();
    for (size_t l = 1; l < lanes_.size(); l++) {
        Lane& lane = *lanes_[l];
        for (auto& alloc : lane.allocs) {
            dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
        }
        ID3D12CommandAllocator* first = lane.allocs[0].Get();
        dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, first, nullptr, IID_PPV_ARGS(&lane.cl));
        lane.cl->Close();
    }
    for (auto& lane : lanes_) {
        if (bounds_dev_) lane->cl.As(&lane->bounds_cl);
    }

    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kQueryCount, 0};
    dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&query_heap_));
    D3D12_HEAP_PROPERTIES readback{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rd = BufferDesc(kQueryCount * sizeof(uint64_t));
    dev_->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                  IID_PPV_ARGS(&query_read_));
}

std::filesystem::path PipelineCachePath() { return app::ExeDir() / "cache" / "pipelines.bin"; }

std::vector<char> ReadWhole(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::vector<char> bytes(size_t(f.tellg()));
    f.seekg(0);
    f.read(bytes.data(), std::streamsize(bytes.size()));
    return bytes;
}

// at: past the last whole record
PipelineBlobs ParseBlobs(const std::vector<char>& file, size_t& at) {
    PipelineBlobs blobs;
    while (file.size() - at >= sizeof(PipelineRecord)) {
        PipelineRecord r;
        std::memcpy(&r, &file[at], sizeof(r));
        if (file.size() - at - sizeof(r) < r.blob_size) break;
        blobs[r.key] = {file.data() + at + sizeof(r), r.blob_size};
        at += sizeof(r) + r.blob_size;
    }
    return blobs;
}

PipelineBlobs ParseOldBlobs(const std::vector<char>& file, size_t at) {
    PipelineBlobs blobs;
    while (file.size() - at >= sizeof(OldPipelineRecord)) {
        OldPipelineRecord r;
        std::memcpy(&r, &file[at], sizeof(r));
        size_t blob = at + sizeof(r) + size_t(r.vs_size) + r.ps_size;
        if (file.size() < blob + r.blob_size) break;
        blobs[Hash64(&r.key, sizeof(r.key))] = {file.data() + blob, r.blob_size};
        at = blob + r.blob_size;
    }
    return blobs;
}

// points into the set and the blobs; any thread
std::vector<BuiltPipeline> D3D12Backend::ListPipelines(const Recipes::Set& set, const PipelineBlobs& blobs, float scale,
                                                       uint32_t msaa) {
    std::vector<BuiltPipeline> listed;
    std::unordered_set<uint64_t> seen;
    auto add = [&](const BuiltPipeline& b, bool made_before) {
        uint64_t key = Hash64(&b.key, sizeof(b.key));
        auto blob = blobs.find(key);
        if ((made_before && blob == blobs.end()) || !seen.insert(key).second) return;
        listed.push_back(b);
        if (blob != blobs.end()) listed.back().blob = blob->second;
    };
    for (size_t i = 0; i < set.recipes.size(); i++) {
        if (!set.Whole(i)) continue;
        const std::vector<uint8_t>& vs = set.Vs(i);
        const std::vector<uint8_t>* ps = set.Ps(i);
        BuiltPipeline b{KeyOf(set.recipes[i].state, scale, msaa), {vs.data(), vs.size()}};
        b.key.vs = Hash64(vs.data(), vs.size());
        if (ps) {
            b.ps = {ps->data(), ps->size()};
            b.key.ps = Hash64(ps->data(), ps->size());
        }
        add(b, false);
        // a cut volume's, in no recipe
        b.key.depth_bounds = 1;
        if (bounds_dev_) add(b, true);
    }
    std::shared_lock shared(shared_lock_);
    std::erase_if(listed, [&](const BuiltPipeline& b) { return pipelines_.contains(Hash64(&b.key, sizeof(b.key))); });
    return listed;
}

// the recipes' pipelines, from an earlier run's blobs if any
void D3D12Backend::LoadPipelines() {
    auto start = std::chrono::steady_clock::now();
    Recipes::Runner run = [this](size_t n, const std::function<void(size_t)>& job) { pool_.Run(n, job); };
    Recipes::Set set = Recipes::Shared().Build(ShaderTarget::Dxil, run);
    PrecompileSources(ShaderTarget::Dxil);
    std::filesystem::path path = PipelineCachePath();
    std::vector<char> file = ReadWhole(path);
    const uint32_t header[2] = {kPipelineCacheMagic, sizeof(PipelineRecord)};
    const uint32_t old_header[2] = {kOldPipelineCacheMagic, sizeof(OldPipelineRecord)};
    size_t at = sizeof(header);
    auto starts = [&](const uint32_t* h) { return file.size() >= at && !std::memcmp(file.data(), h, sizeof(header)); };
    bool old = starts(old_header);
    bool known = starts(header);
    PipelineBlobs blobs;
    if (old) blobs = ParseOldBlobs(file, at);
    else if (known) blobs = ParseBlobs(file, at);

    std::vector<BuiltPipeline> making = ListPipelines(set, blobs, scale_, msaa_);
    std::atomic<bool> stale = false;
    std::atomic<size_t> whole = 0;
    run(making.size(), [&](size_t i) {
        bool had = making[i].blob.CachedBlobSizeInBytes != 0;
        making[i].pso = MakePipeline(making[i]);
        if (making[i].blob.CachedBlobSizeInBytes) return;
        whole++;
        if (had) stale = true;
    });

    // truncated record, stale blob or old layout: rewritten
    bool rewrite = !known || at != file.size() || stale;
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    pipeline_cache_.open(path, std::ios::binary | (rewrite ? std::ios::trunc : std::ios::app));
    if (rewrite) {
        pipeline_cache_.write(reinterpret_cast<const char*>(header), sizeof(header));
        if (!stale) {
            for (const auto& [key, blob] : blobs) WriteBlob(key, blob);
        }
    } else {
        for (const auto& [key, blob] : blobs) stored_.insert(key);
    }
    size_t count = 0;
    for (BuiltPipeline& b : making) {
        if (!b.pso) continue;
        if (stale || !b.blob.CachedBlobSizeInBytes) StorePipeline(b.key, b.pso.Get());
        pipelines_[Hash64(&b.key, sizeof(b.key))] = std::move(b.pso);
        count++;
    }
    pipeline_cache_.flush();
    auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    LOGR("D3D12: %zu recipes, %zu variants (%zu compiled), %zu pipelines ready (%zu without a cached one) in %lld ms%s",
         set.recipes.size(), set.built.size(), set.compiled, count, whole.load(),
         static_cast<long long>(took.count()), stale ? ", driver changed" : "");
}

// on the build threads, the old settings stay on screen meanwhile
void D3D12Backend::PrepareAhead(float scale, uint32_t msaa_set) {
    if (ahead_) ahead_->cancel = true;
    ahead_ = std::make_shared<PipelinesAhead>();
    ahead_->scale = scale;
    ahead_->msaa_set = msaa_set;
    ahead_->msaa = Samples(msaa_set);
    auto make = [this, a = ahead_](size_t i) {
        std::shared_lock lock(g_d3d12_lock);
        if (a->cancel || g_d3d12 != this) return;
        BuiltPipeline& b = a->making[i];
        b.pso = MakePipeline(b);
        if (b.pso) {
            StorePipeline(b.key, b.pso.Get());
            std::lock_guard built(built_lock_);
            built_.push_back(std::move(b));
            built_ready_.store(true, std::memory_order_release);
        }
        if (--a->left == 0) a->done = true;
    };
    Post([this, a = ahead_, make] {
        if (a->cancel) return;
        a->set = Recipes::Shared().Build(ShaderTarget::Dxil, [](size_t n, const std::function<void(size_t)>& job) {
            for (size_t i = 0; i < n; i++) job(i);
        });
        std::shared_lock lock(g_d3d12_lock);
        if (a->cancel || g_d3d12 != this) return;
        a->making = ListPipelines(a->set, {}, a->scale, a->msaa);
        a->left = a->making.size();
        if (a->making.empty()) a->done = true;
        for (size_t i = 0; i < a->making.size(); i++) Post([make, i] { make(i); }, true);
    }, true);
}

// a new scale or MSAA waits for its pipelines
void D3D12Backend::ApplySettings() {
    const float scale = app::RenderScale(guest_h_);
    const uint32_t msaa = app::Get().msaa;
    bool remade = false;
    if (scale == scale_ && msaa == msaa_set_) {
        if (ahead_) ahead_->cancel = true;
        ahead_.reset();
    } else if (!ahead_ || ahead_->scale != scale || ahead_->msaa_set != msaa) {
        PrepareAhead(scale, msaa);
    } else if (ahead_->done) {
        {
            std::lock_guard shared(shared_lock_);
            TakeBuilt();
        }
        Submit(true);
        DropTargets();
        scale_ = scale;
        msaa_set_ = msaa;
        msaa_ = ahead_->msaa;
        LOGR("D3D12: render scale %.3f, MSAA %ux, %zu pipelines made ahead", scale_, msaa_, ahead_->making.size());
        ahead_.reset();
        remade = true;
    }
    if (!hooks_) return;
    if (hooks_->Settings()) {
        Submit(true);
        DropTargets();
        remade = true;
    }
    if (remade) ResetHooks();
}

// a recipe's key at a scale and MSAA, without its shaders
PipelineKey D3D12Backend::KeyOf(const RecipeState& r, float scale, uint32_t msaa) {
    PipelineKey k;
    std::copy(std::begin(r.blend), std::end(r.blend), k.blend);
    k.color_mask = r.color_mask;
    k.color_control = r.color_control;
    k.depth_control = r.depth ? r.depth_control : 0;
    k.stencil = r.stencil;
    k.su_mode = r.su_mode;
    if (r.topology == D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT) k.su_mode &= ~3u;
    if (Bits(k.su_mode, 11, 2)) {
        k.poly_offset[0] = r.poly_offset[0] * scale;
        if (!g_title_depth) k.poly_offset[1] = r.poly_offset[1];
    }
    uint32_t last = 0;
    for (uint32_t i = 0; i < 4; i++) {
        if (r.colors[i]) last = i + 1;
    }
    for (uint32_t i = 0; i < last; i++) k.rt_formats[i] = r.colors[i] ? r.colors[i] : kNullRtvFormat;
    k.ds_format = r.depth ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : 0;
    k.samples = r.samples > 1 ? msaa : 1;
    k.topology = r.topology;
    k.strip_cut = r.strip_cut ? D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF : 0;
    return k;
}

// under pipeline_cache_lock_
void D3D12Backend::WriteBlob(uint64_t key, const D3D12_CACHED_PIPELINE_STATE& blob) {
    if (!stored_.insert(key).second) return;
    PipelineRecord r{key, uint32_t(blob.CachedBlobSizeInBytes)};
    pipeline_cache_.write(reinterpret_cast<const char*>(&r), sizeof(r));
    pipeline_cache_.write(static_cast<const char*>(blob.pCachedBlob), std::streamsize(blob.CachedBlobSizeInBytes));
}

// flushed per pipeline, so a crash keeps the earlier ones
void D3D12Backend::StorePipeline(const PipelineKey& k, ID3D12PipelineState* pso) {
    ComPtr<ID3DBlob> blob;
    if (FAILED(pso->GetCachedBlob(&blob))) return;
    std::lock_guard lock(pipeline_cache_lock_);
    if (!pipeline_cache_.is_open()) return;
    WriteBlob(Hash64(&k, sizeof(k)), {blob->GetBufferPointer(), blob->GetBufferSize()});
    pipeline_cache_.flush();
}

void D3D12Backend::Begin() {
    Rebind();
    Unbind();
}

void D3D12Backend::Rebind() {
    ID3D12DescriptorHeap* heaps[] = {view_heap_.Get(), sampler_heap_.Get()};
    L().cl->SetDescriptorHeaps(2, heaps);
    L().cl->SetGraphicsRootSignature(root_.Get());
    L().cl->SetGraphicsRootDescriptorTable(kRootSamplerHeap, sampler_heap_->GetGPUDescriptorHandleForHeapStart());
    L().binds = {};
}

void D3D12Backend::Submit(bool wait) {
    if (wait) PauseQueries();
    RunStillStores();
    L().cl->Close();
    ID3D12CommandList* lists[] = {L().cl.Get()};
    latency::Executed();
    queue_->ExecuteCommandLists(1, lists);
    queue_->Signal(fence_.Get(), ++fence_value_);
    Frame& f = CurrentFrame();
    f.fence = fence_value_;
    if (!wait) return;
    WaitFence(fence_value_);
    f.alloc->Reset();
    f.still_alloc->Reset();
    FreeGarbage(f);
    RecycleLanes();
    Recycle(f.texels);
    L().cl->Reset(f.alloc.Get(), nullptr);
    Begin();
    ResumeQueries();
}

void D3D12Backend::Kick() {
    if (open_queries_) return Submit(true);
    RunStillStores();
    L().cl->Close();
    ID3D12CommandList* lists[] = {L().cl.Get()};
    latency::Executed();
    queue_->ExecuteCommandLists(1, lists);
    queue_->Signal(fence_.Get(), ++fence_value_);
    CurrentFrame().fence = fence_value_;
    L().cl->Reset(CurrentFrame().alloc.Get(), nullptr);
    Rebind();
}

void D3D12Backend::WaitFence(uint64_t value) {
    if (fence_->GetCompletedValue() >= value) return;
    app::CostTimer timer(app::g_cost.gpu_wait_ns);
    fence_->SetEventOnCompletion(value, event_);
    WaitForSingleObject(event_, INFINITE);
}

uint64_t D3D12Backend::RingRoom(uint64_t size, uint64_t align) {
    UploadChunks& ring = LaneRing();
    size_t at = ring.at;
    // twice the size, or big draws take a chunk each
    uint64_t o = Room(dev_.Get(), ring, size, align, std::max(L().chunk_size, size * 2));
    if (ring.at == at) return o;
    L().upload_epoch++;
    Unbind();
    return o;
}

Alloc D3D12Backend::Upload(uint64_t size, uint64_t align) {
    uint64_t o = RingRoom(size, align);
    return Take(LaneRing(), o, size);
}

Alloc D3D12Backend::UploadTexels(uint64_t size) {
    constexpr uint64_t kAlign = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    UploadChunks& texels = CurrentFrame().texels;
    uint64_t o = Room(dev_.Get(), texels, size, kAlign, kTexelChunk);
    return Take(texels, o, size);
}

D3D12_GPU_VIRTUAL_ADDRESS D3D12Backend::UploadConstants(const void* data, uint32_t size) {
    Alloc a = Upload(size, kCbAlign);
    std::memcpy(a.cpu, data, size);
    return a.gpu;
}

D3D12_GPU_VIRTUAL_ADDRESS D3D12Backend::HeldConstants(uint32_t root, const void* data, uint32_t size) {
    Lane& lane = L();
    bool same = lane.const_gpu[root] && lane.const_size[root] == size;
    if (same && std::memcmp(lane.const_last[root], data, size) == 0) return lane.const_gpu[root];
    std::memcpy(lane.const_last[root], data, size);
    lane.const_size[root] = size;
    lane.const_gpu[root] = UploadConstants(data, size);
    return lane.const_gpu[root];
}

// DrawOnLanes makes room first, lanes never run out
uint32_t D3D12Backend::AllocViews(uint32_t n) {
    std::atomic<uint32_t>& used = views_used_[frame_ % kFrames];
    if (OnRenderThread() && used + n > kViewsPerFrame) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D12: descriptor ring full within a frame, waiting for the GPU");
        Submit(true);
    }
    return uint32_t(frame_ % kFrames) * kViewsPerFrame + used.fetch_add(n);
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::ViewCpu(uint32_t i) const {
    return {view_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * view_inc_};
}
D3D12_GPU_DESCRIPTOR_HANDLE D3D12Backend::ViewGuest(uint32_t i) const {
    return {view_heap_->GetGPUDescriptorHandleForHeapStart().ptr + UINT64(i) * view_inc_};
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::Rtv(uint32_t i) const {
    return {rtv_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * rtv_inc_};
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::CopyView(uint32_t i) const {
    return {copy_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * view_inc_};
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::TextureView(uint32_t i) const {
    return {texture_view_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * view_inc_};
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::Dsv(uint32_t i) const {
    return {dsv_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * dsv_inc_};
}

void D3D12Backend::Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) {
    if (cur == want) return;
    if (!OnRenderThread()) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) LOGR("D3D12: a draw batch met a resource in another state");
        return;
    }
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = cur;
    b.Transition.StateAfter = want;
    L().cl->ResourceBarrier(1, &b);
    cur = want;
}


// target height comes from the scissor
uint32_t D3D12Backend::TargetHeight(const State& s) const {
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    return std::max<uint32_t>({Bits(br, 16, 15), s.tiled_height, 1});
}

// in the first heap with room, or a new one
ComPtr<ID3D12Resource> D3D12Backend::PlaceIn(std::list<SharedHeap>& heaps, D3D12_HEAP_FLAGS kind, uint64_t heap_bytes,
                                             const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state,
                                             const D3D12_CLEAR_VALUE* clear) {
    ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_ALLOCATION_INFO info = dev_->GetResourceAllocationInfo(0, 1, &d);
    if (info.SizeInBytes == UINT64_MAX) return res;
    uint64_t at = 0;
    auto heap = std::find_if(heaps.begin(), heaps.end(), [&](SharedHeap& h) {
        return h.free.Take(info.SizeInBytes, info.Alignment, at);
    });
    if (heap == heaps.end()) {
        D3D12_HEAP_DESC hd{};
        hd.SizeInBytes = std::max(heap_bytes, info.SizeInBytes);
        hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
        hd.Alignment = D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT;
        hd.Flags = kind;
        SharedHeap made{nullptr, Ranges(hd.SizeInBytes)};
        if (FAILED(dev_->CreateHeap(&hd, IID_PPV_ARGS(&made.heap)))) return res;
        made.free.Take(info.SizeInBytes, info.Alignment, at);
        heap = heaps.insert(heaps.end(), std::move(made));
    }
    if (FAILED(dev_->CreatePlacedResource(heap->heap.Get(), at, &d, state, clear, IID_PPV_ARGS(&res)))) {
        heap->free.Give(at, info.SizeInBytes);
        if (heap->free.AllFree()) heaps.erase(heap);
        return res;
    }
    placed_[res.Get()] = Place{&heaps, heap, at, info.SizeInBytes};
    // the memory was another's before
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
    b.Aliasing.pResourceAfter = res.Get();
    L().cl->ResourceBarrier(1, &b);
    return res;
}

// NVIDIA takes 3x the size for a target with its own heap
ComPtr<ID3D12Resource> D3D12Backend::PlaceTarget(const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state,
                                                 const D3D12_CLEAR_VALUE* clear) {
    constexpr uint64_t kHeapBytes = 64ull << 20;
    constexpr uint64_t kPerHeap = 4;  // targets, at least
    uint64_t bytes = std::max(kHeapBytes, dev_->GetResourceAllocationInfo(0, 1, &d).SizeInBytes * kPerHeap);
    return PlaceIn(target_heaps_, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, bytes, d, state, clear);
}

// call once the GPU is past it; an empty heap goes
void D3D12Backend::Free(ComPtr<ID3D12Resource>& r) {
    auto placed = placed_.find(r.Get());
    r.Reset();
    if (placed == placed_.end()) return;
    Place place = placed->second;
    placed_.erase(placed);
    place.heap->free.Give(place.at, place.size);
    if (place.heap->free.AllFree()) place.heaps->erase(place.heap);
}

void D3D12Backend::FreeGarbage(Frame& f) {
    for (ComPtr<ID3D12Resource>& r : f.garbage) Free(r);
    f.garbage.clear();
}

uint64_t TargetMapKey(const Edram& sf, bool depth, uint32_t width, uint64_t key) {
    uint64_t k = uint64_t(sf.base) | uint64_t(sf.format) << 12 | uint64_t(depth) << 16 | uint64_t(sf.samples) << 17 |
                 uint64_t(width) << 24;
    return k ^ key * 0x9E3779B97F4A7C15ull;
}

// raw where the hooks left the console's
DXGI_FORMAT ReadFormat(const Target& t) {
    return t.fmt == ColorFormat(t.surface.format) ? ColorReadFormat(t.surface.format) : t.fmt;
}

Target* D3D12Backend::EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height, bool title) {
    if (width == 0) return nullptr;
    uint64_t key = 0;
    if (hooks_ && !hooks_->TargetKey(sf, depth, key)) return nullptr;
    uint64_t map_key = TargetMapKey(sf, depth, width, title ? ~key : key);
    if (!OnRenderThread()) {
        auto made = targets_.find(map_key);
        bool fits = made != targets_.end() && made->second.res && made->second.height >= height;
        return fits ? &made->second : nullptr;
    }
    Target& t = targets_[map_key];
    t.used = presents_;
    float scale = title ? 1.0f : depth ? scale_ : shrunk_.Scale(map_key, scale_);
    if (t.res && t.height >= height && t.scale == scale) return &t;
    Target old = std::move(t);
    t = {};
    t.used = presents_;
    t.depth = depth;
    t.surface = sf;
    t.samples = HostSamples(sf.samples);
    t.key = key;
    t.width = width;
    t.height = std::max(height, old.height);
    t.scale = scale;
    t.fmt = depth ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : ColorFormat(sf.format);
    if (hooks_) hooks_->MakeTarget(sf, depth, t.width, t.height, t.scale, t.samples, t.fmt);
    t.w = uint32_t(std::ceil(t.width * t.scale));
    t.h = uint32_t(std::ceil(t.height * t.scale));
    DXGI_FORMAT resource = t.fmt == ColorFormat(sf.format) ? ColorResourceFormat(sf.format) : t.fmt;
    D3D12_RESOURCE_DESC d = TextureDesc(depth ? DXGI_FORMAT_R32G8X24_TYPELESS : resource, t.w, t.h);
    d.SampleDesc.Count = t.samples;
    d.Flags = depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = t.fmt;
    t.state = depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_RENDER_TARGET;
    t.res = PlaceTarget(d, t.state, &cv);
    if (!t.res) {
        LOGE("D3D12: target %ux%u format %u failed", t.w, t.h, sf.format);
        if (old.res) {
            (depth ? free_dsv_ : free_rtv_).push_back(old.view);
            Release(old.res);
        }
        span_clears_.erase(&t);
        targets_.erase(map_key);
        return nullptr;
    }
    std::vector<uint32_t>& pool = depth ? free_dsv_ : free_rtv_;
    if (old.res) {
        t.view = old.view;
        t.tag = old.tag;
        Release(old.res);
        ReleasePicture(old.copy);
        ReleasePicture(old.stencil);
    } else if (!pool.empty()) {
        t.view = pool.back();
        pool.pop_back();
    }
    if (depth) {
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        dv.ViewDimension = t.samples > 1 ? D3D12_DSV_DIMENSION_TEXTURE2DMS : D3D12_DSV_DIMENSION_TEXTURE2D;
        dev_->CreateDepthStencilView(t.res.Get(), &dv, Dsv(t.view));
        L().cl->ClearDepthStencilView(Dsv(t.view), D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0, 0, 0, nullptr);
    } else {
        D3D12_RENDER_TARGET_VIEW_DESC rv{};
        rv.Format = t.fmt;
        rv.ViewDimension = t.samples > 1 ? D3D12_RTV_DIMENSION_TEXTURE2DMS : D3D12_RTV_DIMENSION_TEXTURE2D;
        dev_->CreateRenderTargetView(t.res.Get(), &rv, Rtv(t.view));
        float black[4] = {};
        L().cl->ClearRenderTargetView(Rtv(t.view), black, 0, nullptr);
    }
    // a grown target keeps what was drawn
    if (old.res && t.samples == 1 && old.fmt == t.fmt && old.scale == t.scale) {
        Transition(old.res.Get(), old.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION dst{t.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION src{old.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    return &t;
}

// fewer until every format supports them; 0 is 1
uint32_t D3D12Backend::Samples(uint32_t want) {
    static constexpr DXGI_FORMAT kFormats[] = {
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16_FLOAT,   DXGI_FORMAT_R16G16B16A16_FLOAT,  DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R32G32_FLOAT,   DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    };
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](DXGI_FORMAT f) {
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q{f, n};
        HRESULT hr = dev_->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q, sizeof(q));
        return SUCCEEDED(hr) && q.NumQualityLevels;
    };
    while (n > 1 && !std::all_of(std::begin(kFormats), std::end(kFormats), has)) n /= 2;
    LOGR("D3D12: MSAA %ux (asked %u)", n, want);
    return n;
}

void D3D12Backend::DropTargets() {
    for (auto& [key, t] : targets_) {
        (t.depth ? free_dsv_ : free_rtv_).push_back(t.view);
        Free(t.res);
    }
    targets_.clear();
    span_clears_.clear();
    cap_rt_ = nullptr;
    cap_ds_ = nullptr;
    Unbind();
}

uint32_t SurfacePitch(const State& s) { return Bits(s.Reg(kRbSurfaceInfo), 0, 14); }
uint32_t SurfaceSamples(const State& s) { return 1u << std::min<uint32_t>(Bits(s.Reg(kRbSurfaceInfo), 16, 2), 2); }
uint32_t TargetWidth(const State& s) { return std::max(SurfacePitch(s), s.tiled_width); }

uint32_t ColorInfo(const State& s, uint32_t i) { return s.Reg(i == 0 ? kRbColorInfo : kRbColor1Info + i - 1); }

// _AS_ formats share EDRAM bytes with their base format
uint32_t EdramColorFormat(uint32_t f) {
    constexpr uint32_t k2_10_10_10_As10_10_10_10 = 10;
    constexpr uint32_t k2_10_10_10_FloatAs16_16_16_16 = 12;
    if (f == k2_10_10_10_As10_10_10_10) return 2;
    if (f == k2_10_10_10_FloatAs16_16_16_16) return 3;
    return f;
}

// RB_COLOR_INFO formats
constexpr uint32_t kColor2_10_10_10 = 2;
constexpr uint32_t kColor2_10_10_10Float = 3;

// a float target copied out through its integer form
bool RawResolve(const State& s, const ResolveArgs& r, const Target& src) {
    if (src.depth || src.surface.format != kColor2_10_10_10Float) return false;
    return EdramColorFormat(Bits(ColorInfo(s, r.source), 16, 4)) == kColor2_10_10_10;
}

Target* D3D12Backend::ColorTarget(const State& s, uint32_t i, uint32_t height, bool tested) {
    Edram sf = ColorSurface(s, i);
    uint32_t width = TargetWidth(s);
    // a float target saved through its integer form is the same one
    if (sf.format == kColor2_10_10_10) {
        Edram held = sf;
        held.format = kColor2_10_10_10Float;
        uint64_t key = 0;
        bool keyed = !hooks_ || hooks_->TargetKey(held, false, key);
        auto made = targets_.find(TargetMapKey(held, false, width, key));
        if (keyed && made != targets_.end() && made->second.res) sf = held;
    }
    if (tested && scale_ < 1 && OnRenderThread()) shrunk_.Tested(TargetMapKey(sf, false, width, 0));
    return EnsureTarget(sf, false, width, height);
}

Target* D3D12Backend::DepthTarget(const State& s, uint32_t height, bool title) {
    return EnsureTarget(DepthSurface(s), true, TargetWidth(s), height, title);
}

// EDRAM tiles: 80x16 32-bit samples, 40x16 64-bit
uint32_t D3D12Backend::SpanTiles(const Target& t) const {
    const Edram& sf = t.surface;
    uint32_t tile_w = !t.depth && WideColor(sf.format) ? 40 : 80;
    uint32_t sx = sf.samples == 4 ? 2 : 1;
    uint32_t sy = sf.samples >= 2 ? 2 : 1;
    uint32_t cols = (sf.pitch * sx + tile_w - 1) / tile_w;
    uint32_t rows = (t.height * sy + kTileRows - 1) / kTileRows;
    return cols * rows;
}

void D3D12Backend::ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil,
                               const D3D12_RECT* rects, uint32_t count) {
    if (auto held = span_clears_.find(&t); held != span_clears_.end()) {
        if (count) {
            ApplySpanClear(t);
        } else {
            uint32_t colors = flags & kClearColors ? kClearColors : 0;
            held->second.flags &= ~(t.depth ? flags & (kClearZ | kClearStencil) : colors);
            if (!held->second.flags) span_clears_.erase(held);
        }
    }
    if (t.depth) {
        D3D12_CLEAR_FLAGS f = D3D12_CLEAR_FLAGS(((flags & kClearZ) ? D3D12_CLEAR_FLAG_DEPTH : 0) |
                                                ((flags & kClearStencil) ? D3D12_CLEAR_FLAG_STENCIL : 0));
        if (!f) return;
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        L().cl->ClearDepthStencilView(Dsv(t.view), f, HostDepth(z), stencil, count, rects);
    } else if (flags & kClearColors) {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float held[4] = {color[0] / t.range, color[1] / t.range, color[2] / t.range, color[3]};
        L().cl->ClearRenderTargetView(Rtv(t.view), held, count, rects);
    }
}

// clearing EDRAM clears every target in the range
void D3D12Backend::ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil) {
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

void D3D12Backend::ApplySpanClear(Target& t) {
    if (!OnRenderThread()) return;
    auto held = span_clears_.find(&t);
    if (held == span_clears_.end()) return;
    SpanClear c = held->second;
    span_clears_.erase(held);
    ClearTarget(t, c.flags, c.color, c.z, c.stencil, nullptr, 0);
}


void D3D12Backend::Adopt(Shader& s, const std::string&) {
    auto& host = s.host[size_t(ShaderTarget::Dxil)];
    if (!host) host = std::make_unique<DxilShader>();
}

Variant* D3D12Backend::EnsureVariant(Shader* s, const ShaderOptions& opt) {
    Lane& lane = L();
    Lane::LastVariant& last = lane.variants[s->stage == ShaderStage::Vertex ? 0 : 1];
    if (last.shader != s || std::memcmp(&last.opt, &opt, sizeof(opt)) != 0) {
        uint64_t key = Hash64(&opt, sizeof(opt), s->hash);
        auto kept = lane.kept_variants.find(key);
        bool same = kept != lane.kept_variants.end() && kept->second->source == s &&
                    std::memcmp(&kept->second->opt, &opt, sizeof(opt)) == 0;
        last.variant = same ? kept->second : nullptr;
        if (!last.variant) {
            std::lock_guard lock(shared_lock_);
            last.variant = FindVariant(s, opt);
            lane.kept_variants[key] = last.variant;
        }
        last.shader = s;
        last.opt = opt;
    }
    if (last.variant->building.load(std::memory_order_acquire)) {
        Want(last.variant->wanted);
        return nullptr;
    }
    return last.variant->dxil.empty() ? nullptr : last.variant;
}

void BuildVariant(Variant& v, const std::string& hlsl, const wchar_t* profile) {
    if (!CompileHlsl(hlsl, profile, v.dxil)) v.dxil.clear();
    v.key = Hash64(v.dxil.data(), v.dxil.size());
    v.building.store(false, std::memory_order_release);
}

Variant* D3D12Backend::FindVariant(Shader* s, const ShaderOptions& opt) {
    uint64_t key = Hash64(&opt, sizeof(opt), s->hash);
    auto& v = Host(s).variants[key];
    if (v) return v.get();
    v = std::make_unique<Variant>();
    v->source = s;
    v->opt = opt;
    std::string hlsl = TranslateShader(s->stage, s->code.data(), s->code.size(), opt, v->info);
    const wchar_t* profile = s->stage == ShaderStage::Vertex ? L"vs_6_0" : (opt.barycentrics ? L"ps_6_1" : L"ps_6_0");
    Build(*v, std::move(hlsl), profile);
    return v.get();
}

// from the cache, else on a build thread when async
void D3D12Backend::Build(Variant& v, std::string hlsl, const wchar_t* profile) {
    g_perf.shaders++;
    if (FindHlsl(hlsl, profile, v.dxil)) {
        v.key = Hash64(v.dxil.data(), v.dxil.size());
    } else if (Async()) {
        v.building = true;
        Want(v.wanted);
        auto build = [variant = &v, hlsl = std::move(hlsl), profile] { BuildVariant(*variant, hlsl, profile); };
        PostShader(std::move(build), v.wanted, false);
    } else {
        BuildVariant(v, hlsl, profile);
    }
}

void FillBlend(const PipelineKey& k, D3D12_BLEND_DESC& d) {
    d.AlphaToCoverageEnable = Bits(k.color_control, 4, 1);
    d.IndependentBlendEnable = TRUE;
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t b = k.blend[i];
        D3D12_RENDER_TARGET_BLEND_DESC& rt = d.RenderTarget[i];
        rt.SrcBlend = BlendFactor(Bits(b, 0, 5), false);
        rt.BlendOp = BlendOp(Bits(b, 5, 3));
        rt.DestBlend = BlendFactor(Bits(b, 8, 5), false);
        rt.SrcBlendAlpha = BlendFactor(Bits(b, 16, 5), true);
        rt.BlendOpAlpha = BlendOp(Bits(b, 21, 3));
        rt.DestBlendAlpha = BlendFactor(Bits(b, 24, 5), true);
        // one, zero, add on both = no blending
        rt.BlendEnable = (b & 0x1FFF1FFF) != 0x00010001;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = UINT8(Bits(k.color_mask, 4 * i, 4));
    }
}

void FillDepthStencil(const PipelineKey& k, D3D12_DEPTH_STENCIL_DESC& d) {
    uint32_t c = k.depth_control;
    d.DepthEnable = Bits(c, 1, 1);
    d.DepthWriteMask = Bits(c, 2, 1) ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    d.DepthFunc = DepthCompare(Bits(c, 4, 3));
    d.StencilEnable = Bits(c, 0, 1);
    d.StencilReadMask = UINT8(Bits(k.stencil, 0, 8));
    d.StencilWriteMask = UINT8(Bits(k.stencil, 8, 8));
    auto face = [&](uint32_t at, D3D12_DEPTH_STENCILOP_DESC& f) {
        f.StencilFunc = Compare(Bits(c, at, 3));
        f.StencilFailOp = D3D12_STENCIL_OP(Bits(c, at + 3, 3) + 1);
        f.StencilPassOp = D3D12_STENCIL_OP(Bits(c, at + 6, 3) + 1);
        f.StencilDepthFailOp = D3D12_STENCIL_OP(Bits(c, at + 9, 3) + 1);
    };
    face(8, d.FrontFace);
    face(Bits(c, 7, 1) ? 20 : 8, d.BackFace);
}

void FillRasterizer(const PipelineKey& k, D3D12_RASTERIZER_DESC& d) {
    uint32_t m = k.su_mode;
    d.FillMode = Bits(m, 3, 2) && Bits(m, 5, 3) == 1 ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
    d.CullMode = Bits(m, 0, 1) ? D3D12_CULL_MODE_FRONT : (Bits(m, 1, 1) ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_NONE);
    d.FrontCounterClockwise = !Bits(m, 2, 1);
    if (Bits(m, 11, 2)) {
        // 24-bit depth units, negated for reversed depth
        d.DepthBias = -int32_t(k.poly_offset[1] * 16777216.0f);
        d.SlopeScaledDepthBias = g_title_depth ? k.poly_offset[0] : -k.poly_offset[0];
    }
    d.DepthClipEnable = TRUE;
    d.MultisampleEnable = Bits(m, 15, 1);
}

void D3D12Backend::FillPipelineDesc(const PipelineKey& k, D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const {
    d.pRootSignature = root_.Get();
    FillBlend(k, d.BlendState);
    d.SampleMask = UINT_MAX;
    FillRasterizer(k, d.RasterizerState);
    FillDepthStencil(k, d.DepthStencilState);
    d.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(k.strip_cut);
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE(k.topology);
    for (uint32_t i = 0; i < 4; i++) {
        d.RTVFormats[i] = DXGI_FORMAT(k.rt_formats[i]);
        if (k.rt_formats[i]) d.NumRenderTargets = i + 1;
    }
    d.DSVFormat = DXGI_FORMAT(k.ds_format);
    d.SampleDesc.Count = k.samples;
}

template <D3D12_PIPELINE_STATE_SUBOBJECT_TYPE kType, class T>
struct alignas(void*) PipelinePart {
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type = kType;
    T value;
};

// depth bounds only come in a stream; such draws have no colour
HRESULT D3D12Backend::CreatePipeline(const PipelineKey& k, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d,
                                     ComPtr<ID3D12PipelineState>& out) const {
    if (!k.depth_bounds) return dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&out));
    if (!bounds_dev_) return E_NOTIMPL;
    const D3D12_DEPTH_STENCIL_DESC& ds = d.DepthStencilState;
    struct {
        PipelinePart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, ID3D12RootSignature*> root;
        PipelinePart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, D3D12_SHADER_BYTECODE> vs;
        PipelinePart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC> raster;
        PipelinePart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, D3D12_DEPTH_STENCIL_DESC1> depth;
        PipelinePart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE> topology;
        PipelinePart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, DXGI_FORMAT> format;
        PipelinePart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, DXGI_SAMPLE_DESC> samples;
        PipelinePart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, D3D12_CACHED_PIPELINE_STATE> cached;
    } parts;
    parts.root.value = d.pRootSignature;
    parts.vs.value = d.VS;
    parts.raster.value = d.RasterizerState;
    parts.depth.value = {ds.DepthEnable, ds.DepthWriteMask, ds.DepthFunc, ds.StencilEnable, ds.StencilReadMask,
                         ds.StencilWriteMask, ds.FrontFace, ds.BackFace, TRUE};
    parts.topology.value = d.PrimitiveTopologyType;
    parts.format.value = d.DSVFormat;
    parts.samples.value = d.SampleDesc;
    parts.cached.value = d.CachedPSO;
    D3D12_PIPELINE_STATE_STREAM_DESC stream{sizeof(parts), &parts};
    return bounds_dev_->CreatePipelineState(&stream, IID_PPV_ARGS(&out));
}

ID3D12PipelineState* D3D12Backend::EnsurePipeline(const PipelineKey& k, const Variant& vs, const Variant* ps,
                                                  Drawn drawn) {
    Lane& lane = L();
    if (lane.last_pso && std::memcmp(&k, &lane.last_key, sizeof(k)) == 0) return lane.last_pso;
    lane.last_key = k;
    uint64_t key = Hash64(&k, sizeof(k));
    auto kept = lane.pipelines.find(key);
    if (kept != lane.pipelines.end()) {
        lane.last_pso = kept->second;
        return lane.last_pso;
    }
    std::lock_guard lock(shared_lock_);
    lane.last_pso = FindPipeline(k, vs, ps, drawn);
    // null while building, looked for again
    if (lane.last_pso) lane.pipelines.emplace(key, lane.last_pso);
    return lane.last_pso;
}

ID3D12PipelineState* D3D12Backend::FindPipeline(const PipelineKey& k, const Variant& vs, const Variant* ps,
                                                Drawn drawn) {
    if (built_ready_.load(std::memory_order_acquire)) TakeBuilt();
    if (drawn.state) {
        RecipeState r = RecipeOf(*drawn.state, k, *drawn.bound, k.topology, k.strip_cut != 0);
        Recipes::Shared().Record(vs.source, vs.opt, ps ? ps->source : nullptr, ps ? &ps->opt : nullptr, r);
    }
    uint64_t key = Hash64(&k, sizeof(k));
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second.Get();
    BuiltPipeline b{k, {vs.dxil.data(), vs.dxil.size()}};
    if (ps) b.ps = {ps->dxil.data(), ps->dxil.size()};
    if (Async()) {
        if (!building_.insert(key).second) return nullptr;
        g_perf.pipelines++;
        Post([this, b]() mutable {
            std::shared_lock lock(g_d3d12_lock);
            if (g_d3d12 != this) return;
            b.pso = MakePipeline(b);
            if (b.pso) StorePipeline(b.key, b.pso.Get());
            std::lock_guard built(built_lock_);
            built_.push_back(std::move(b));
            built_ready_.store(true, std::memory_order_release);
        }, true);
        return nullptr;
    }
    g_perf.pipelines++;
    b.pso = MakePipeline(b);
    if (b.pso) StorePipeline(b.key, b.pso.Get());
    pipelines_[key] = b.pso;
    return b.pso.Get();
}

// drops a blob the driver refuses; any thread
ComPtr<ID3D12PipelineState> D3D12Backend::MakePipeline(BuiltPipeline& b) const {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    FillPipelineDesc(b.key, d);
    d.VS = b.vs;
    d.PS = b.ps;
    d.CachedPSO = b.blob;
    ComPtr<ID3D12PipelineState> pso;
    if (b.blob.CachedBlobSizeInBytes && SUCCEEDED(CreatePipeline(b.key, d, pso))) return pso;
    d.CachedPSO = b.blob = {};
    if (FAILED(CreatePipeline(b.key, d, pso))) {
        LOGE("D3D12: pipeline %016llx failed", static_cast<unsigned long long>(Hash64(&b.key, sizeof(b.key))));
    }
    return pso;
}

void D3D12Backend::TakeBuilt() {
    std::lock_guard lock(built_lock_);
    built_ready_ = false;
    for (BuiltPipeline& b : built_) {
        uint64_t key = Hash64(&b.key, sizeof(b.key));
        building_.erase(key);
        pipelines_.try_emplace(key, std::move(b.pso));  // draws may hold the one F3 made
    }
    built_.clear();
}

ID3D12PipelineState* D3D12Backend::EnsureResolvePipeline(DXGI_FORMAT rtv, bool ms, bool filter) {
    uint64_t key = uint64_t(rtv) << 2 | uint64_t(filter) << 1 | ms;
    auto& pso = resolve_pipelines_[key];
    if (pso) return pso.Get();
    std::string src = std::string("#define MS ") + (ms ? "1" : "0") + "\n#define FILTER " + (filter ? "1" : "0") + "\n" +
                      (filter ? kShownHlsl : "") + kResolveHlsl;
    std::vector<uint8_t> vs;
    std::vector<uint8_t> ps;
    if (!CompileHlsl("#define vs main\n" + src, L"vs_6_0", vs)) return nullptr;
    if (!CompileHlsl("#define ps main\n" + src, L"ps_6_0", ps)) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.pRootSignature = root_.Get();
    d.VS = {vs.data(), vs.size()};
    d.PS = {ps.data(), ps.size()};
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = rtv;
    d.SampleDesc.Count = 1;
    dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso));
    return pso.Get();
}


// four lanes side by side instead of one multiply chain
uint64_t SpanHash(const void* data, size_t n, uint64_t seed) {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    constexpr size_t kLanes = 4;
    auto* p = static_cast<const uint8_t*>(data);
    uint64_t h[kLanes] = {seed, seed + 1, seed + 2, seed + 3};
    size_t i = 0;
    for (; i + kLanes * 8 <= n; i += kLanes * 8) {
        for (size_t k = 0; k < kLanes; k++) {
            uint64_t v;
            std::memcpy(&v, p + i + k * 8, 8);
            h[k] = (h[k] ^ v) * kMul;
            h[k] ^= h[k] >> 29;
        }
    }
    return Hash64(h, sizeof(h), Hash64(p + i, n - i, n));
}

template <class F>
void EachSpan(const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels, F f) {
    for (size_t i = 0; i < levels.size();) {
        const xenos::Level& l = levels[i];
        uint64_t bytes = 0;
        for (; i < levels.size() && levels[i].address == l.address; i++) {  // packed tail
            bytes = std::max<uint64_t>(bytes, levels[i].bytes);
        }
        uint64_t total = uint64_t(l.face_stride) * (t.depth - 1) + bytes;
        f(l.address, uint32_t(std::min<uint64_t>(total, UINT32_MAX - l.address)));
    }
}

uint64_t GuestHash(const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels) {
    uint64_t h = 0;
    EachSpan(t, levels, [&](uint32_t address, uint32_t size) { h = SpanHash(Guest(address), size, h); });
    return h;
}

// stable checks before watching pages, well past a 15 fps video
constexpr uint32_t kWatchAfter = 240;

uint32_t PhysicalOf(uint32_t address) { return address & (mem::kPhysicalSize - 1); }

uint64_t GuestBytes(const Texture& tex) {
    uint64_t bytes = 0;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t, uint32_t size) { bytes += size; });
    return bytes;
}

uint64_t PageWrites(const Texture& tex) {
    uint64_t sum = 0;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t address, uint32_t size) {
        sum += mem::WriteSum(PhysicalOf(address), size);
    });
    return sum;
}

bool Unwritten(Texture& tex) {
    if (!tex.watched) return false;
    uint64_t writes = mem::Writes();
    if (writes == tex.writes_seen) return true;
    if (PageWrites(tex) != tex.write_sum) {
        tex.watched = false;
        tex.stable = 0;
        return false;
    }
    tex.writes_seen = writes;
    return true;
}

bool WatchPages(Texture& tex) {
    tex.writes_seen = mem::Writes();
    tex.write_sum = PageWrites(tex);
    bool ok = true;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t address, uint32_t size) {
        ok = ok && mem::Watch(PhysicalOf(address), size);
    });
    tex.watched = ok;
    return ok;
}

DXGI_FORMAT HostTextureFormat(const xenos::TextureFetch& t) {
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool is_signed = std::any_of(std::begin(t.sign), std::end(t.sign), [](xenos::Sign s) {
        return s == xenos::Sign::Signed;
    });
    return is_signed && fi.host_signed != DXGI_FORMAT_UNKNOWN ? fi.host_signed : fi.host;
}

// committed resource per texture cost ~0.25 ms each: placed instead
constexpr uint64_t kTextureHeapSize = 128ull << 20;

ComPtr<ID3D12Resource> D3D12Backend::PlaceTexture(const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state) {
    return PlaceIn(texture_heaps_, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, kTextureHeapSize, d, state, nullptr);
}

Texture* D3D12Backend::EnsureTexture(const xenos::TextureFetch& t) {
    if (!t.base || xenos::Info(t.format).convert == xenos::Convert::Unsupported) return nullptr;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    if (levels.empty()) return nullptr;
    uint64_t key = Hash64(&levels[0], levels.size() * sizeof(xenos::Level),
                          uint64_t(t.format) | uint64_t(t.dimension) << 8 | uint64_t(t.depth) << 16 |
                              uint64_t(HostTextureFormat(t)) << 32);
    Texture& tex = textures_[key];
    if (!tex.res) {
        bool volume = t.dimension == xenos::Dimension::D3;
        tex.format = HostTextureFormat(t);
        tex.levels = uint32_t(levels.size());
        // BC textures are whole blocks on the host
        uint32_t block = xenos::Info(t.format).host_block;
        uint32_t w = (t.width + block - 1) / block * block;
        uint32_t h = (t.height + block - 1) / block * block;
        D3D12_RESOURCE_DESC d = TextureDesc(tex.format, w, h, t.depth, tex.levels, volume);
        tex.state = D3D12_RESOURCE_STATE_COPY_DEST;
        tex.res = PlaceTexture(d, tex.state);
        if (!tex.res) {
            textures_.erase(key);
            return nullptr;
        }
        tex.checked = ~0ull;
        tex.guest = t;
        tex.guest_levels = xenos::TrimTail(t, levels);
    }
    if (tex.checked != presents_) {
        tex.checked = presents_;
        if (!Unwritten(tex)) CheckBytes(tex, t);
    }
    if (tex.pack_gen != texturedumper::Generation()) LatchPackKey(tex, t);
    if (tex.pack_key) LatchPackImage(tex);
    return &tex;
}

void D3D12Backend::LatchPackKey(Texture& tex, const xenos::TextureFetch& t) {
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
void D3D12Backend::LatchPackImage(Texture& tex) {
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

void D3D12Backend::CreatePackTexture(Texture& r, const texturedumper::Image& img) {
    r.format = img.format;
    r.levels = uint32_t(img.levels.size());
    D3D12_RESOURCE_DESC d = TextureDesc(r.format, img.width, img.height, 1, r.levels);
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    r.state = D3D12_RESOURCE_STATE_COPY_DEST;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, r.state, nullptr, IID_PPV_ARGS(&r.res)))) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    for (uint32_t l = 0; l < r.levels; l++) UploadRows(r.res.Get(), l, img.levels[l].px, img.levels[l].pitch);
}

// pack changed: images made again when drawn
void D3D12Backend::ReleasePackTextures() {
    for (auto& [key, pack] : pack_textures_) CurrentFrame().garbage.push_back(pack.res);
    pack_textures_.clear();
    texture_views_.clear();
    texture_view_resets_++;
}

// rehashed and uploaded on change
void D3D12Backend::CheckBytes(Texture& tex, const xenos::TextureFetch& t) {
    bool watching = false;
    if (tex.stable >= kWatchAfter) {
        watching = WatchPages(tex);
        if (!watching) tex.stable = 0;
    }
    uint64_t h = !watching && tex.hashed_for == presents_ ? NextHash(tex) : GuestHash(t, tex.guest_levels);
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

uint64_t D3D12Backend::NextHash(Texture& tex) {
    TakeHash(tex);
    while (tex.next_state.load(std::memory_order_acquire) != kHashDone) std::this_thread::yield();
    return tex.next_hash;
}

// hashed for the next frame on pool threads
void D3D12Backend::HashAhead() {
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

Texture* D3D12Backend::FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::array<uint32_t, 6> key;
    std::copy(fetch, fetch + 6, key.begin());
    if (!OnRenderThread()) {
        auto made = frame_textures_.find(key);
        return made != frame_textures_.end() ? made->second : nullptr;
    }
    auto [it, added] = frame_textures_.try_emplace(key, nullptr);
    if (added) it->second = EnsureTexture(t);
    return it->second;
}

void CopyRows(const std::vector<uint8_t>& rows, uint32_t pitch, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp,
              UINT row_count, UINT64 row_size, uint32_t z, uint8_t* out) {
    for (UINT r = 0; r < row_count; r++) {
        size_t src = size_t(r) * pitch;
        if (src + row_size > rows.size()) break;
        std::memcpy(out + (size_t(z) * row_count + r) * fp.Footprint.RowPitch, rows.data() + src, size_t(row_size));
    }
}

void D3D12Backend::UploadTexture(Texture& tex, const xenos::TextureFetch& t) {
    std::vector<xenos::Level> levels = xenos::Levels(t);
    bool volume = t.dimension == xenos::Dimension::D3;
    uint32_t faces = volume ? 1 : t.depth;
    Transition(tex.res.Get(), tex.state, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_RESOURCE_DESC desc = tex.res->GetDesc();
    std::vector<uint8_t> rows;
    tex.flags = 0;
    g_perf.tex_uploads++;
    for (uint32_t face = 0; face < faces; face++) {
        for (uint32_t l = 0; l < levels.size(); l++) {
            uint32_t sub = l + face * tex.levels;
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
            UINT row_count;
            UINT64 row_size;
            UINT64 total;
            dev_->GetCopyableFootprints(&desc, sub, 1, 0, &fp, &row_count, &row_size, &total);
            Alloc a = UploadTexels(total);
            g_perf.tex_bytes += total;
            uint32_t planes = volume ? fp.Footprint.Depth : 1;
            const uint8_t* memory = Guest(0);
            for (uint32_t z = 0; z < planes; z++) {
                uint32_t pitch = 0;
                xenos::LoadLevel(memory, t, levels[l], volume ? z : face, rows, pitch);
                if (hooks_) hooks_->Decoded(t, volume ? z : face, l, rows, pitch, tex.flags);
                CopyRows(rows, pitch, fp, row_count, row_size, z, a.cpu);
            }
            fp.Offset = a.offset;
            D3D12_TEXTURE_COPY_LOCATION dst{tex.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            dst.SubresourceIndex = sub;
            D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            src.PlacedFootprint = fp;
            L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
    }
}

void D3D12Backend::UploadRows(ID3D12Resource* res, uint32_t sub, const std::vector<uint8_t>& rows, uint32_t pitch) {
    D3D12_RESOURCE_DESC desc = res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT row_count;
    UINT64 row_size;
    UINT64 total;
    dev_->GetCopyableFootprints(&desc, sub, 1, 0, &fp, &row_count, &row_size, &total);
    Alloc a = UploadTexels(total);
    CopyRows(rows, pitch, fp, row_count, row_size, 0, a.cpu);
    fp.Offset = a.offset;
    D3D12_TEXTURE_COPY_LOCATION dst{res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    dst.SubresourceIndex = sub;
    D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    src.PlacedFootprint = fp;
    L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

UINT ComponentMapping(const xenos::TextureFetch& t) {
    return D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(t.swizzle[0], t.swizzle[1], t.swizzle[2], t.swizzle[3]);
}

// 3D or stacked fetch of a 2D texture, sampled as 2D
bool FlatFetch(const TextureBinding& b, const xenos::TextureFetch& t) {
    return b.dimension == uint8_t(xenos::Dimension::D3) && t.dimension == xenos::Dimension::D2;
}

bool DeepFetch(const TextureBinding& b, const xenos::TextureFetch& t) {
    return b.dimension == uint8_t(xenos::Dimension::D2) && t.dimension == xenos::Dimension::D3;
}

// the resolve a fetch reads in place of guest memory, null for none
Resolved* D3D12Backend::FindResolved(const xenos::TextureFetch& t, const TextureBinding& b, ShaderStage stage,
                                     uint32_t slot) {
    uint64_t key = 0;
    if (hooks_) hooks_->Sample(t.base, stage, slot, key);
    auto resolved = resolved_.find(ResolvedKey(t.base, key));
    if (resolved == resolved_.end()) return nullptr;
    Resolved* r = &resolved->second;
    // sizes take turns at an address, match the fetch's
    if (r->width != t.width || r->height != t.height) {
        auto [first, last] = spare_resolved_.equal_range(resolved->first);
        auto spare = std::find_if(first, last, [&](const auto& e) {
            return e.second.width == t.width && e.second.height == t.height;
        });
        if (spare != last) r = &spare->second;
    }
    if (OnRenderThread()) r->used = presents_;
    // BC fetch never reads a resolve: address reused
    bool blocks = xenos::Info(t.format).block > 1 && r->copied != int32_t(t.format);
    bool cube = b.dimension == uint8_t(xenos::Dimension::Cube);
    bool fits = r->faces > 1 ? cube : b.dimension <= 1 || FlatFetch(b, t);
    return fits && !blocks ? r : nullptr;
}

void ReadFetch(const State& s, uint32_t index, uint32_t out[6]) {
    for (uint32_t k = 0; k < 6; k++) out[k] = Be32(s.fetch + (index * 6 + k) * 4);
}

// flat, deep and gamma masks of the stage's fetches
void FlatFetches(const State& s, const ShaderInfo& info, bool flat[32], bool deep[32], uint8_t gamma[32]) {
    for (uint32_t i = 0; i < info.textures.size() && i < 32; i++) {
        uint32_t fetch[6];
        ReadFetch(s, info.textures[i].fetch, fetch);
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        // the sign is the stored component's, before the swizzle
        for (uint32_t c = 0; c < 4; c++) {
            if (t.swizzle[c] < 4 && t.sign[t.swizzle[c]] == xenos::Sign::Gamma) gamma[i] |= 1u << c;
        }
        uint8_t dim = info.textures[i].dimension;
        if (dim != uint8_t(xenos::Dimension::D3) && dim != uint8_t(xenos::Dimension::D2)) continue;
        flat[i] = FlatFetch(info.textures[i], t);
        deep[i] = DeepFetch(info.textures[i], t);
    }
}

void ExpAdjusts(const State& s, const ShaderInfo& info, int8_t adjust[32], uint8_t mask[32]) {
    for (uint32_t i = 0; i < info.textures.size() && i < 32; i++) {
        uint32_t fetch[6];
        ReadFetch(s, info.textures[i].fetch, fetch);
        xenos::ExpAdjust(xenos::DecodeTextureFetch(fetch), adjust[i], mask[i]);
    }
}

void D3D12Backend::FetchOptions(const State& s, const ShaderInfo& info, uint32_t side, ShaderOptions& o) {
    Lane::FetchOpts& c = L().fetch_opts[side];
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
        std::fill(std::begin(c.gamma), std::end(c.gamma), uint8_t(0));
        FlatFetches(s, info, c.flat, c.deep, c.gamma);
        ExpAdjusts(s, info, c.exp_adjust, c.exp_mask);
    }
    std::copy(std::begin(c.flat), std::end(c.flat), o.flat);
    std::copy(std::begin(c.deep), std::end(c.deep), o.deep);
    std::copy(std::begin(c.exp_adjust), std::end(c.exp_adjust), o.exp_adjust);
    std::copy(std::begin(c.exp_mask), std::end(c.exp_mask), o.exp_mask);
    std::copy(std::begin(c.gamma), std::end(c.gamma), o.gamma);
}

// what the hooks' Sampled makes of each texture the stage binds
void D3D12Backend::TexFlags(const State& s, const ShaderInfo& info, ShaderStage stage, uint8_t flags[32]) {
    for (uint32_t i = 0; i < info.textures.size() && i < 32; i++) {
        uint32_t fetch[6];
        ReadFetch(s, info.textures[i].fetch, fetch);
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        bool resolve = FindResolved(t, info.textures[i], stage, i) != nullptr;
        Texture* tex = resolve ? nullptr : FrameTexture(fetch, t);
        hooks_->Sampled(t, resolve, tex ? tex->flags : 0, flags[i]);
    }
}

uint32_t D3D12Backend::MakeTextureView(const ViewKey& key, const D3D12_SHADER_RESOURCE_VIEW_DESC& v) {
    std::lock_guard lock(shared_lock_);
    if (texture_views_.size() >= kTextureViews) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D12: %u texture views made, starting over", kTextureViews);
        texture_views_.clear();
        texture_view_resets_++;
    }
    Lane& lane = L();
    if (lane.view_resets != texture_view_resets_) {
        lane.texture_views.clear();
        lane.view_resets = texture_view_resets_;
    }
    auto [view, added] = texture_views_.try_emplace(key, uint32_t(texture_views_.size()));
    if (added) {
        ID3D12Resource* res = key.fits ? key.tex->res.Get() : nullptr;
        dev_->CreateShaderResourceView(res, &v, TextureView(view->second));
    }
    lane.texture_views.emplace(key, view->second);
    return view->second;
}

Shown D3D12Backend::FillTextureView(const TextureBinding& b, const uint32_t fetch[6], D3D12_CPU_DESCRIPTOR_HANDLE at,
                                    ShaderStage stage, uint32_t slot) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Shader4ComponentMapping = ComponentMapping(t);
    if (Resolved* found = FindResolved(t, b, stage, slot)) {
        Resolved& r = *found;
        Transition(r.res.Get(), r.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        v.Format = r.format;
        v.ViewDimension = r.faces > 1 ? D3D12_SRV_DIMENSION_TEXTURECUBE : D3D12_SRV_DIMENSION_TEXTURE2D;
        if (r.faces > 1) {
            v.TextureCube.MipLevels = r.levels;
        } else {
            v.Texture2D.MipLevels = r.levels;
        }
        dev_->CreateShaderResourceView(r.res.Get(), &v, at);
        // whole pixel centres: host texel i holds title position i / s
        float shift = r.faces > 1 || r.half_centres ? 0 : (r.scale - 1) / 2;
        bool title = r.scale == 1 && scale_ != 1;
        return {r.res.Get(), &r.state, shift, r.faces == 1 && !title, r.soft, SceneCopy(r.width, r.height, r.faces)};
    }
    Texture* tex = FrameTexture(fetch, t);
    if (tex && tex->swap) tex = tex->swap;
    v.Format = tex ? tex->format : DXGI_FORMAT_R8G8B8A8_UNORM;
    bool flat = FlatFetch(b, t);
    bool deep = DeepFetch(b, t);
    uint8_t dim = b.dimension;
    if (flat) dim = uint8_t(xenos::Dimension::D2);
    if (deep) dim = uint8_t(xenos::Dimension::D3);
    switch (dim) {
        case 2:
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            v.Texture3D.MipLevels = tex ? tex->levels : 1;
            break;
        case 3:
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            v.TextureCube.MipLevels = tex ? tex->levels : 1;
            break;
        default:
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            v.Texture2D.MipLevels = tex ? tex->levels : 1;
            break;
    }
    // textures the host can't hold read zero
    bool plane = t.dimension == xenos::Dimension::D1 || t.dimension == xenos::Dimension::D2;
    bool fits = tex && (b.dimension != 3 || t.dimension == xenos::Dimension::Cube) &&
                (b.dimension != 2 || t.dimension == xenos::Dimension::D3 || flat) &&
                (b.dimension >= 2 || plane || deep);
    if (fits) Transition(tex->res.Get(), tex->state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    ViewKey key{tex, uint32_t(b.dimension), v.Shader4ComponentMapping, fits};
    Lane& lane = L();
    if (lane.view_resets != texture_view_resets_) {
        lane.texture_views.clear();
        lane.view_resets = texture_view_resets_;
    }
    auto kept = lane.texture_views.find(key);
    uint32_t view = kept != lane.texture_views.end() ? kept->second : MakeTextureView(key, v);
    dev_->CopyDescriptorsSimple(1, at, TextureView(view), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    if (!fits) return {};
    return {tex->res.Get(), &tex->state};
}

// instruction filters override the fetch constant's
D3D12_SAMPLER_DESC D3D12Backend::SamplerDesc(const TextureBinding& b, const uint32_t fetch[6]) const {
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
    D3D12_SAMPLER_DESC d{};
    if (aniso > 1) {
        d.Filter = D3D12_FILTER_ANISOTROPIC;
        d.MaxAnisotropy = 1u << (aniso - 1);
    } else {
        d.Filter = D3D12_ENCODE_BASIC_FILTER(min & 1 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             mag & 1 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             mip == 1 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             D3D12_FILTER_REDUCTION_TYPE_STANDARD);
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
    return d;
}

// waits for the GPU only while the next heap is in use
void D3D12Backend::NextSamplerHeap() {
    sampler_fences_[sampler_at_] = fence_value_ + 1;
    sampler_at_ = (sampler_at_ + 1) % kSamplerHeaps;
    if (sampler_fences_[sampler_at_] > fence_value_) {
        Submit(true);
    } else {
        WaitFence(sampler_fences_[sampler_at_]);
    }
    sampler_heap_ = sampler_heaps_[sampler_at_];
    sampler_sets_.clear();
    samplers_used_ = 0;
    sampler_switches_++;
    Begin();
}

uint32_t D3D12Backend::SamplerRun(const D3D12_SAMPLER_DESC* descs, uint32_t n) {
    uint64_t key = Hash64(descs, n * sizeof(D3D12_SAMPLER_DESC), n);
    Lane& lane = L();
    if (lane.sampler_switches != sampler_switches_) {
        lane.sampler_sets.clear();
        lane.sampler_switches = sampler_switches_;
    }
    auto kept = lane.sampler_sets.find(key);
    if (kept != lane.sampler_sets.end()) return kept->second;
    std::lock_guard lock(shared_lock_);
    auto it = sampler_sets_.find(key);
    if (it == sampler_sets_.end()) {
        if (samplers_used_ + n > kSamplerCount) {
            if (!OnRenderThread()) return 0;
            NextSamplerHeap();
            lane.sampler_sets.clear();
            lane.sampler_switches = sampler_switches_;
        }
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = sampler_heap_->GetCPUDescriptorHandleForHeapStart();
        for (uint32_t i = 0; i < n; i++) {
            dev_->CreateSampler(&descs[i], {cpu.ptr + SIZE_T(samplers_used_ + i) * sampler_inc_});
        }
        it = sampler_sets_.emplace(key, samplers_used_).first;
        samplers_used_ += n;
    }
    lane.sampler_sets.emplace(key, it->second);
    return it->second;
}

D3D12_GPU_DESCRIPTOR_HANDLE D3D12Backend::SamplerTable(uint32_t first) const {
    return {sampler_heap_->GetGPUDescriptorHandleForHeapStart().ptr + UINT64(first) * sampler_inc_};
}

void D3D12Backend::NullViews(uint32_t first, uint32_t count) {
    if (count) dev_->CopyDescriptorsSimple(count, ViewCpu(first), CopyView(0), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

uint32_t D3D12Backend::BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t first,
                                    uint32_t slots, uint32_t* samplers, bool& made) {
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    Binds::Stage& kept = L().binds.stages[side];
    bool direct = stage == ShaderStage::Vertex && L().direct;
    bool still = stage == ShaderStage::Vertex && L().still.vertices;
    made = false;
    if (!hooks_ && t_lane_ && s.fetch && kept.bank == s.fetch && kept.info == &info && kept.direct == direct &&
        kept.still == still) {
        std::copy_n(kept.samplers, used, samplers);
        L().draw_resolves[side] = kept.resolves;
        return kept.table;
    }
    Table t;
    t.info = &info;
    t.aniso = app::Get().aniso;
    t.direct = direct;
    t.still = still;
    for (uint32_t i = 0; i < used; i++) ReadFetch(s, info.textures[i].fetch, t.fetch[i]);
    size_t fetch_bytes = used * sizeof(t.fetch[0]);
    kept.bank = t_lane_ ? s.fetch : nullptr;
    bool same = !hooks_ && kept.info == &info && kept.aniso == t.aniso && kept.direct == t.direct &&
                kept.still == t.still;
    if (same && std::memcmp(kept.fetch, t.fetch, fetch_bytes) == 0) {
        std::copy_n(kept.samplers, used, samplers);
        L().draw_resolves[side] = kept.resolves;
        return kept.table;
    }
    uint64_t from = uint64_t(t.direct) << 63 | uint64_t(t.still) << 62;
    uint64_t key = Hash64(t.fetch, fetch_bytes, uint64_t(uintptr_t(&info)) + t.aniso + from);
    auto found = L().tables[side].find(key);
    bool hit = !hooks_ && found != L().tables[side].end() && found->second.info == &info &&
               found->second.aniso == t.aniso && found->second.direct == t.direct &&
               found->second.still == t.still && std::memcmp(found->second.fetch, t.fetch, fetch_bytes) == 0;
    if (hit) {
        for (uint32_t i = 0; i < used; i++) {
            const Shown& shown = found->second.shown[i];
            if (shown.res) Transition(shown.res, *shown.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        }
        t.table = found->second.table;
        std::copy_n(found->second.samplers, used, t.samplers);
        t.resolves = found->second.resolves;
    } else {
        made = true;
        t.table = AllocViews(first + slots);
        for (uint32_t i = 0; i < used; i++) {
            const TextureBinding& b = info.textures[i];
            t.shown[i] = FillTextureView(b, t.fetch[i], ViewCpu(t.table + first + i), stage, i);
            D3D12_SAMPLER_DESC d = SamplerDesc(b, t.fetch[i]);
            t.samplers[i] = SamplerRun(&d, 1);
            if (t.shown[i].copy && !xenos::IsDepthFormat(xenos::DecodeTextureFetch(t.fetch[i]).format))
                t.resolves.copies |= 1u << i;
            if (t.shown[i].planar) {
                bool point = D3D12_DECODE_MIN_FILTER(d.Filter) == D3D12_FILTER_TYPE_POINT &&
                             D3D12_DECODE_MAG_FILTER(d.Filter) == D3D12_FILTER_TYPE_POINT;
                t.resolves.slots |= 1u << i;
                if (point) t.resolves.point |= 1u << i;
                xenos::TextureFetch fetch = xenos::DecodeTextureFetch(t.fetch[i]);
                bool depth = xenos::IsDepthFormat(fetch.format);
                if (point && depth) t.resolves.depth |= 1u << i;
                t.resolves.shift = t.shown[i].shift;
                if (!depth && t.shown[i].shift > 0) NoteScreen(t.resolves, fetch, t.shown[i].soft, i);
            }
        }
        NullViews(t.table + first + used, slots - used);
        if (!hooks_) L().tables[side][key] = t;
    }
    kept.info = &info;
    kept.aniso = t.aniso;
    kept.direct = t.direct;
    kept.still = t.still;
    std::memcpy(kept.fetch, t.fetch, fetch_bytes);
    kept.table = t.table;
    std::copy_n(t.samplers, used, kept.samplers);
    kept.resolves = t.resolves;
    L().draw_resolves[side] = t.resolves;
    std::copy_n(t.samplers, used, samplers);
    return t.table;
}

// physical memory as a GPU buffer for in-place streams
void D3D12Backend::OpenGuestMemory() {
    ComPtr<ID3D12Device3> dev3;
    if (!mem::PhysicalMapping() || FAILED(dev_.As(&dev3)) ||
        FAILED(dev3->OpenExistingHeapFromAddress(mem::Base() + mem::kPhysical64k, IID_PPV_ARGS(&guest_heap_)))) {
        LOGR("D3D12: physical memory can't be read in place, vertices are copied");
        guest_heap_.Reset();
        return;
    }
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = guest_heap_->GetDesc().SizeInBytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
    if (d.Width < mem::kPhysicalSize || FAILED(dev_->CreatePlacedResource(guest_heap_.Get(), 0, &d, D3D12_RESOURCE_STATE_COMMON,
                                                       nullptr, IID_PPV_ARGS(&guest_buf_)))) {
        LOGR("D3D12: physical memory can't be read in place, vertices are copied");
        guest_buf_.Reset();
        guest_heap_.Reset();
    }
}

bool D3D12Backend::DirectStreams(const DrawArgs& a, const ShaderInfo& vs) {
    if (!guest_buf_ || !a.fenced || !a.streams || vs.fetches.empty()) return false;
    const uint8_t* base = mem::Base();
    bool all = true;
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        uint64_t va = uint64_t(sf.data - base);
        if (!sf.data || sf.data < base || va < mem::kPhysical64k || va >= (1ull << 32) || sf.size <= sf.first) {
            return false;
        }
        uint32_t pa = mem::PhysicalFromVirtual(uint32_t(va));
        uint32_t bytes = sf.size - sf.first;
        if (uint64_t(pa) + bytes > mem::kPhysicalSize) return false;
        DirectStream& d = L().direct_streams[sf.data];
        if (d.pa != pa || d.bytes != bytes) d = {pa, bytes};
        if (d.watched && mem::Writes() != d.writes_seen) {
            if (mem::WriteSum(pa, bytes) != d.write_sum) {
                d.watched = false;
                d.rewrites++;
            } else {
                d.writes_seen = mem::Writes();
            }
        }
        if (!d.watched) {
            all = false;
            d.writes_seen = mem::Writes();
            d.write_sum = mem::WriteSum(pa, bytes);
            if (d.rewrites >= kDirectRewrites || d.write_sum > (bytes / mem::kPage + 1) * kPageRewrites) continue;
            if (!mem::Watch(pa, bytes)) {
                d.rewrites = kDirectRewrites;
                continue;
            }
            d.watched = true;
            d.since = frame_;
            continue;
        }
        all = all && frame_ >= d.since + kDirectFrames;
    }
    return all;
}


uint32_t PipelineDepthControl(uint32_t c) {
    uint32_t used = 0;
    if (Bits(c, 1, 1)) used |= 0x76;
    if (Bits(c, 0, 1)) used |= Bits(c, 7, 1) ? 0xFFFFFF81 : 0x000FFF01;
    return c & used;
}

void D3D12Backend::FillKeyStates(const State& s, float scale, PipelineKey& k) const {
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
        if (!g_title_depth) k.poly_offset[1] = s.RegF(kPaSuPolyOffsetFrontScale + 1);
    }
}

bool D3D12Backend::BindTargets(const State& s, const ShaderInfo& ps, PipelineKey& k, Bound& b) {
    uint32_t height = TargetHeight(s);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv[4];
    uint32_t count = 0;
    b = {TargetWidth(s), height, scale_};
    bool tested = DepthTested(s.Reg(kRbDepthControl));
    L().rt_bound = 0;
    for (uint32_t i = 0; i < 4; i++) {
        if (!(ps.exports >> i & 1) || !Bits(s.Reg(kRbColorMask), 4 * i, 4)) continue;
        Target* t = ColorTarget(s, i, height, tested);
        if (!t) continue;
        L().rt_bound |= 1u << i;
        ApplySpanClear(*t);
        Transition(t->res.Get(), t->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        if (!b.rt) b.rt = t;
        b.color[i] = t;
        k.rt_formats[i] = t->fmt;
        while (count < i) {
            k.rt_formats[count] = kNullRtvFormat;
            rtv[count++] = Rtv(kNullRtv);
        }
        rtv[count++] = Rtv(t->view);
    }
    Target* ds = nullptr;
    if (Bits(s.Reg(kRbDepthControl), 0, 3)) {
        ds = DepthTarget(s, height, scale_ < 1 && b.rt && b.rt->scale == 1);
        if (ds) {
            ApplySpanClear(*ds);
            Transition(ds->res.Get(), ds->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            k.ds_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        }
    }
    if (!count && !ds) return false;
    b.ds = ds;
    const Target& sized = b.rt ? *b.rt : *ds;
    b.scale = sized.scale;
    k.samples = sized.samples;
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = ds ? Dsv(ds->view) : D3D12_CPU_DESCRIPTOR_HANDLE{};
    TargetViews views;
    for (uint32_t i = 0; i < count; i++) views.rtv[i] = rtv[i].ptr;
    views.dsv = dsv.ptr;
    if (Latch(L().binds.targets, views)) {
        L().cl->OMSetRenderTargets(count, count ? rtv : nullptr, FALSE, ds ? &dsv : nullptr);
    }
    return true;
}

// drawn or waited, set on every target the draw has bound
void D3D12Backend::Flag(const Bound& b, bool Target::*flag) {
    for (Target* t : b.color) {
        if (t) t->*flag = true;
    }
    if (b.ds) b.ds->*flag = true;
}

// shaders still building: Resolve skips targets that only waited
void D3D12Backend::LeaveOut(const State& s) {
    static const ShaderInfo kNoPixelShader;
    PipelineKey k;
    Bound b;
    if (BindTargets(s, s.ps ? s.ps->info : kNoPixelShader, k, b)) Flag(b, &Target::waited);
}

void D3D12Backend::FillDrawConstants(const State& s, const Bound& b, DrawConstants& c) const {
    float w = std::ceil(b.w * b.scale) / b.scale;
    float h = std::ceil(b.h * b.scale) / b.scale;
    uint32_t vte = s.Reg(kPaClVteCntl);
    auto vp = [&](uint32_t i, float fallback) { return Bits(vte, i, 1) ? s.RegF(kPaClVportXScale + i) : fallback; };
    float xs = vp(0, 1);
    float xo = vp(1, 0);
    float ys = vp(2, 1);
    float yo = vp(3, 0);
    float zs = vp(4, 1);
    float zo = vp(5, 0);
    if (Bits(s.Reg(kPaSuScModeCntl), 16, 1)) {
        uint32_t wo = s.Reg(kPaScWindowOffset);
        xo += float(SignedBits(wo, 0, 15));
        yo += float(SignedBits(wo, 16, 15));
    }
    // D3D9 pixel centres are whole: shift half a host pixel
    bool whole_centres = !Bits(s.Reg(kPaSuVtxCntl), 0, 1);
    bool centred = app::kGame.half_pixel_offset;
    if (whole_centres) {
        float half = centred ? 0.5f : 0.5f / b.scale;
        xo += half;
        yo += half;
    }
    c = {};
    c.resolve_centred = whole_centres && centred ? 1.0f : 0.0f;
    // bit 1 tests, bits 4 to 6 the function, 7 always
    uint32_t depth_control = s.Reg(kRbDepthControl);
    bool compares_depth = Bits(depth_control, 1, 1) && Bits(depth_control, 4, 3) != 7;
    c.snap_centres = whole_centres && centred && !compares_depth;
    c.ndc_scale[0] = xs * 2 / w;
    c.ndc_scale[1] = -ys * 2 / h;
    c.ndc_scale[2] = zs;
    c.ndc_offset[0] = xo * 2 / w - 1;
    c.ndc_offset[1] = 1 - yo * 2 / h;
    c.ndc_offset[2] = zo + DepthOffset(s);
    c.point_ndc[0] = 2 / w;
    c.point_ndc[1] = 2 / h;
    uint32_t cc = s.Reg(kRbColorControl);
    c.alpha_func = Bits(cc, 3, 1) ? Bits(cc, 0, 3) : 7;
    c.alpha_ref = s.RegF(kRbAlphaRef);
    c.vpos_scale = 1 / b.scale;
    c.centre_shift = whole_centres ? (b.scale - 1) / 2 : 0;
    c.vtx_fmt = Bits(vte, 8, 3);
    // bits 0-5 user planes, 16 clipping off
    uint32_t clip = s.Reg(kPaClClipCntl);
    for (uint32_t i = 0; i < 6; i++) {
        bool on = Bits(clip, i, 1) && !Bits(clip, 16, 1);
        if (on) std::memcpy(c.clip[i], s.clip_planes[i], sizeof(c.clip[i]));
    }
    for (uint32_t i = 0; i < 4; i++) {
        c.color_exp[i] = float(SignedBits(ColorInfo(s, i), 20, 6));
        bool float10 = EdramColorFormat(Bits(ColorInfo(s, i), 16, 4)) == kColor2_10_10_10Float;
        if (float10) c.float10 |= 1u << i;
    }
}

Rect D3D12Backend::GuestScissor(const State& s, uint32_t w, uint32_t h) const {
    uint32_t tl = s.Reg(kPaScWindowScissorTl);
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    int32_t x1 = Bits(tl, 0, 15);
    int32_t y1 = Bits(tl, 16, 15);
    int32_t x2 = Bits(br, 0, 15);
    int32_t y2 = Bits(br, 16, 15);
    if (!Bits(tl, 31, 1)) {
        uint32_t wo = s.Reg(kPaScWindowOffset);
        x1 += SignedBits(wo, 0, 15);
        x2 += SignedBits(wo, 0, 15);
        y1 += SignedBits(wo, 16, 15);
        y2 += SignedBits(wo, 16, 15);
    }
    const Rect& p = s.predicated;
    if (p.x2 > p.x1) {
        x1 = std::max(x1, p.x1);
        y1 = std::max(y1, p.y1);
        x2 = std::max(std::min(x2, p.x2), x1);
        y2 = std::max(std::min(y2, p.y2), y1);
    }
    auto clamp = [](int32_t v, uint32_t limit) { return std::clamp(v, 0, int32_t(limit)); };
    return {clamp(x1, w), clamp(y1, h), clamp(x2, w), clamp(y2, h)};
}

D3D12_RECT D3D12Backend::HostRect(const Rect& r, float scale) const {
    auto edge = [scale](int32_t v) { return LONG(std::ceil(v * scale)); };
    return {edge(r.x1), edge(r.y1), edge(r.x2), edge(r.y2)};
}

bool DirectTopology(uint32_t prim, D3D12_PRIMITIVE_TOPOLOGY& topo) {
    switch (prim) {
        case kPrimLineList: topo = D3D_PRIMITIVE_TOPOLOGY_LINELIST; return true;
        case kPrimLineStrip: topo = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP; return true;
        case kPrimTriangleList: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST; return true;
        case kPrimTriangleStrip: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP; return true;
        default: return false;
    }
}

struct IndexRange {
    uint32_t min;
    uint32_t max;
};

IndexRange CopyIndices16(const uint8_t* in, uint32_t count, bool swap, uint32_t* out) {
    uint16_t lo = 0xFFFF;
    uint16_t hi = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint16_t v;
        std::memcpy(&v, in + i * 2, 2);
        v = swap ? __builtin_bswap16(v) : v;
        bool cut = v == 0xFFFF;
        lo = std::min(lo, v);
        hi = std::max(hi, uint16_t(cut ? 0 : v));
        out[i] = cut ? 0xFFFFFFFFu : v;
    }
    return {lo, hi};
}

template <class Swap>
IndexRange CopyIndices32(const uint8_t* in, uint32_t count, Swap swap, uint32_t* out) {
    uint32_t lo = UINT32_MAX;
    uint32_t hi = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t v;
        std::memcpy(&v, in + i * 4, 4);
        v = swap(v);
        bool cut = v == 0xFFFF || v == 0xFFFFFFFF;
        lo = std::min(lo, cut ? UINT32_MAX : v);
        hi = std::max(hi, cut ? 0u : v);
        out[i] = v;
    }
    return {lo, hi};
}

IndexRange CopyIndices32(const uint8_t* in, uint32_t count, xenos::Endian e, uint32_t* out) {
    auto swap8in16 = [](uint32_t v) { return (v & 0xFF00FF00u) >> 8 | (v & 0x00FF00FFu) << 8; };
    auto swap8in32 = [](uint32_t v) { return __builtin_bswap32(v); };
    auto swap16in32 = [](uint32_t v) { return v >> 16 | v << 16; };
    auto none = [](uint32_t v) { return v; };
    switch (e) {
        case xenos::Endian::Swap8In16: return CopyIndices32(in, count, swap8in16, out);
        case xenos::Endian::Swap8In32: return CopyIndices32(in, count, swap8in32, out);
        case xenos::Endian::Swap16In32: return CopyIndices32(in, count, swap16in32, out);
        default: return CopyIndices32(in, count, none, out);
    }
}

bool D3D12Backend::MakeStillBuffer() {
    if (still_buffer_) return true;
    if (still_failed_) return false;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC bd = BufferDesc(kStillBytes);
    HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&still_buffer_));
    if (SUCCEEDED(hr)) return true;
    still_failed_ = true;
    LOGR("D3D12: no memory for still buffers");
    return false;
}

StillDraw D3D12Backend::PlaceStill(const DrawArgs& a, const ShaderInfo& vs) {
    if (!MakeStillBuffer()) return {};
    D3D12_PRIMITIVE_TOPOLOGY topo;
    auto store = [this](uint32_t at, const void* bytes, uint32_t size) { StoreStill(at, bytes, size); };
    return still_.Place(a, vs, DirectTopology(a.prim, topo), presents_, store);
}

void D3D12Backend::StoreStill(uint32_t at, const void* bytes, uint32_t size) {
    Alloc stage = UploadTexels(size);
    std::memcpy(stage.cpu, bytes, size);
    if (!std::exchange(still_open_, true)) still_list_->Reset(CurrentFrame().still_alloc.Get(), nullptr);
    still_list_->CopyBufferRegion(still_buffer_.Get(), at, stage.res, stage.offset, size);
}

// own submit: the buffer decays to COMMON, no barrier needed
void D3D12Backend::RunStillStores() {
    if (!std::exchange(still_open_, false)) return;
    still_list_->Close();
    ID3D12CommandList* lists[] = {still_list_.Get()};
    queue_->ExecuteCommandLists(1, lists);
}

bool D3D12Backend::StillIndices(uint32_t& count, uint32_t& min, uint32_t& max) {
    const StillDraw& d = L().still;
    if (!d.indices) return false;
    count = d.count;
    min = d.min;
    max = d.max;
    D3D12_GPU_VIRTUAL_ADDRESS at = still_buffer_->GetGPUVirtualAddress() + d.index_at;
    D3D12_INDEX_BUFFER_VIEW v{at, UINT(count) * 4, DXGI_FORMAT_R32_UINT};
    L().cl->IASetIndexBuffer(&v);
    return true;
}

bool D3D12Backend::UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max) {
    uint32_t format = uint32_t(a.index32) | a.index_endian << 1;
    KeptIndices& kept = L().kept_indices[KeptSlot(a.indices, a.count, format)];
    bool same = kept.epoch == L().upload_epoch && kept.data == a.indices && kept.count == a.count &&
                kept.format == format;
    if (a.IndicesStay() && same) {
        min = kept.min;
        max = kept.max;
        D3D12_INDEX_BUFFER_VIEW v{kept.gpu, UINT(a.count) * 4, DXGI_FORMAT_R32_UINT};
        L().cl->IASetIndexBuffer(&v);
        return true;
    }
    Alloc ib = Upload(size_t(a.count) * 4, 4);
    auto* out = reinterpret_cast<uint32_t*>(ib.cpu);
    xenos::Endian e = xenos::Endian(a.index_endian);
    bool swap16 = e == xenos::Endian::Swap8In16;  // only 8in16 stays within a 16-bit index
    IndexRange r = a.index32 ? CopyIndices32(a.indices, a.count, e, out)
                             : CopyIndices16(a.indices, a.count, swap16, out);
    if (r.min > r.max) return false;
    min = r.min;
    max = r.max;
    if (a.IndicesStay()) kept = {a.indices, a.count, format, L().upload_epoch, ib.gpu, min, max};
    D3D12_INDEX_BUFFER_VIEW v{ib.gpu, UINT(a.count) * 4, DXGI_FORMAT_R32_UINT};
    L().cl->IASetIndexBuffer(&v);
    return true;
}

bool D3D12Backend::UploadIndices(const DrawArgs& a, D3D12_PRIMITIVE_TOPOLOGY& topo, uint32_t& count, uint32_t& min,
                                 uint32_t& max) {
    count = a.count;
    if (a.indices && DirectTopology(a.prim, topo)) {
        return count && (StillIndices(count, min, max) || UploadDirectIndices(a, min, max));
    }
    if (StillIndices(count, min, max)) {
        topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        return true;
    }
    std::vector<uint32_t>& src = L().index_src;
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
    std::vector<uint32_t>& out = L().index_out;
    out.clear();
    switch (a.prim) {
        case kPrimPointList: {
            // a quad a point, the corner in the index's low 3 bits
            topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
            Alloc ib = Upload(src.size() * 6 * 4, 4);
            auto* quads = reinterpret_cast<uint32_t*>(ib.cpu);
            count = 0;
            min = UINT32_MAX;
            max = 0;
            for (uint32_t v : src) {
                if (v == 0xFFFFFFFF) continue;
                min = std::min(min, v);
                max = std::max(max, v);
                for (uint32_t c = 0; c < 6; c++) quads[count++] = v << 3 | c;
            }
            if (!count) return false;
            D3D12_INDEX_BUFFER_VIEW view{ib.gpu, UINT(count) * 4, DXGI_FORMAT_R32_UINT};
            L().cl->IASetIndexBuffer(&view);
            return true;
        }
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
            if (!std::exchange(logged, true)) LOGR("D3D12: primitive type %u left out", a.prim);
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
    Alloc ib = Upload(list.size() * 4, 4);
    std::memcpy(ib.cpu, list.data(), list.size() * 4);
    D3D12_INDEX_BUFFER_VIEW v{ib.gpu, UINT(list.size() * 4), DXGI_FORMAT_R32_UINT};
    L().cl->IASetIndexBuffer(&v);
    return true;
}

// an index the shader computed may reach any vertex
bool ReadsAnywhere(const DrawArgs& a, const ShaderInfo& vs, const uint8_t* data) {
    if (!vs.fetch_anywhere) return false;
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        if (vs.fetches[k].anywhere && a.streams[k].data == data) return true;
    }
    return false;
}

// upper bound, before the indices are read
uint64_t DrawRoom(const DrawArgs& a, const ShaderInfo& vs, bool direct) {
    constexpr uint64_t kPointIndices = 6 * 4;  // bytes a point's quad takes, the most of any primitive's vertex
    D3D12_PRIMITIVE_TOPOLOGY topo;
    uint64_t room = kDrawConsts + a.count * (DirectTopology(a.prim, topo) ? 4 : kPointIndices);
    if (direct) return std::min(room, kDrawUploads);  // its vertices are read in place
    uint64_t reach = a.count;  // vertices between the first and the last it reads
    if (a.indices) reach = a.index32 ? UINT32_MAX : 0x10000;
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        auto same = [&](const StreamFetch& o) { return o.data == sf.data && o.fetch.stride == sf.fetch.stride; };
        if (std::any_of(a.streams, a.streams + k, same)) continue;  // copied once
        uint64_t whole = sf.size > sf.first ? sf.size - sf.first : 0;
        uint64_t read = reach * std::max(sf.fetch.stride, 4u);
        room += ReadsAnywhere(a, vs, sf.data) ? whole : std::min(whole, read);
    }
    return std::min(room, kDrawUploads);
}

// raw: the vertex shader decodes them
D3D12_GPU_VIRTUAL_ADDRESS D3D12Backend::UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min,
                                                      uint32_t max) {
    std::vector<VertexFetchConstant>& fetch = L().stream_consts;
    fetch.assign(std::max<size_t>(vs.fetches.size(), 1), {});
    if (L().still.vertices) {
        for (size_t k = 0; k < vs.fetches.size(); k++) {
            fetch[k] = a.streams[k].fetch;
            fetch[k].format |= a.streams[k].endian << 8;
            fetch[k].address += L().still.streams[k];
        }
        return HeldConstants(kRootFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
    }
    if (L().direct) {
        for (size_t k = 0; k < vs.fetches.size(); k++) {
            const StreamFetch& sf = a.streams[k];
            VertexFetchConstant c = sf.fetch;
            c.format |= sf.endian << 8;
            c.address += mem::PhysicalFromVirtual(uint32_t(sf.data - mem::Base())) - sf.first;
            fetch[k] = c;
        }
        return HeldConstants(kRootFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
    }
    auto& copied = L().stream_copies;
    copied.clear();
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        VertexFetchConstant c = sf.fetch;
        c.format |= sf.endian << 8;
        uint32_t stride = std::max(c.stride, 4u);
        auto key = std::make_pair(sf.data, stride);
        auto it = std::find_if(copied.begin(), copied.end(), [&](const auto& c) { return c.first == key; });
        if (it == copied.end()) {
            bool anywhere = ReadsAnywhere(a, vs, sf.data);
            int64_t low = anywhere ? 0 : std::max<int64_t>(int64_t(min) + a.base_vertex, 0);
            int64_t high = anywhere ? UINT32_MAX : std::max<int64_t>(int64_t(max) + a.base_vertex + 1, 0);
            uint64_t first = std::max<uint64_t>(uint64_t(low) * stride, sf.first);
            uint64_t end = std::min<uint64_t>(uint64_t(high) * stride, sf.size);
            uint64_t bytes = end > first ? end - first : 0;
            const uint8_t* from = sf.data + (first - sf.first);
            const uint8_t* tail = sf.data + (std::max(end, first) - sf.first);
            KeptVertices& kept = anywhere ? L().kept_vertices[KeptSlot(tail, 0, 0)]
                                          : L().kept_vertices[KeptSlot(sf.data, first, end)];
            bool range = anywhere ? kept.tail == tail && kept.data <= from
                                  : !kept.tail && kept.data == sf.data && kept.first == first && kept.end == end;
            // the title may write past an earlier draw's data unfenced
            bool same = range && kept.epoch == L().upload_epoch && (!anywhere || kept.data == from);
            bool held = range && kept.chunk == L().vertex_chunk && kept.frame == frame_ && Unwritten(kept);
            if (a.fenced && (same || held)) {
                if (held) kept.rewrites = 0;
                uint64_t at = kept.offset + uint64_t(from - (anywhere ? kept.data : from));
                copied.emplace_back(key, uint32_t(at - first));
            } else {
                Alloc v = Upload(std::max<uint64_t>(bytes, 16), 16);
                if (v.res != L().vertex_chunk) {
                    static bool logged = false;
                    if (!std::exchange(logged, true)) LOGR("D3D12: vertex data past its upload chunk reads as zero");
                } else if (a.fenced) {
                    uint32_t rewrites = range ? kept.rewrites : 0;
                    kept = {anywhere ? from : sf.data, first, end, L().upload_epoch, v.offset, anywhere ? tail : nullptr,
                            v.res, frame_};
                    kept.rewrites = rewrites;
                    if (anywhere && bytes >= kWatchedStream && rewrites < kRewritesWatched) WatchKept(kept, from, bytes);
                }
                if (bytes) std::memcpy(v.cpu, from, size_t(bytes));
                copied.emplace_back(key, uint32_t(v.offset - first));
            }
            it = copied.end() - 1;
        }
        c.address += it->second;
        fetch[k] = c;
    }
    return HeldConstants(kRootFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
}

// big endian from the title's banks; blend: RB_BLENDCONTROL
void D3D12Backend::BindConstants(const State& s, D3D12_GPU_VIRTUAL_ADDRESS fetch, DrawConstants& c, const Target* rt,
                                 uint32_t blend) {
    static const uint64_t kNone[2] = {};
    const uint8_t* floats = hooks_ ? hooked_constants_.Edit(*hooks_, s, c, rt, blend) : s.consts;
    BindFloats(kRootVsConsts, floats, s.vs->info.constants);
    BindFloats(kRootPsConsts, floats + kConstBytes, s.ps ? s.ps->info.constants : kNone);
    Lane& l = L();
    if (t_lane_ && s.bools && s.bools == l.flow_bools && s.loops == l.flow_loops && l.const_gpu[kRootFlow]) {
        if (Latch(l.binds.roots[kRootFlow], l.const_gpu[kRootFlow]))
            l.cl->SetGraphicsRootConstantBufferView(kRootFlow, l.const_gpu[kRootFlow]);
    } else {
        uint8_t flow[sizeof(FlowConstants)];
        std::memcpy(flow, s.bools, 32);
        std::memcpy(flow + 32, s.loops, 128);
        D3D12_GPU_VIRTUAL_ADDRESS& held = L().const_gpu[kRootFlow];
        if (!held || std::memcmp(L().const_last[kRootFlow], flow, sizeof(flow)) != 0) {
            Alloc a = Upload(sizeof(flow), kCbAlign);
            for (uint32_t i = 0; i < sizeof(flow); i += 4) {
                uint32_t v = Be32(flow + i);
                std::memcpy(a.cpu + i, &v, 4);
            }
            std::memcpy(L().const_last[kRootFlow], flow, sizeof(flow));
            held = a.gpu;
        }
        if (Latch(L().binds.roots[kRootFlow], held)) L().cl->SetGraphicsRootConstantBufferView(kRootFlow, held);
        l.flow_bools = t_lane_ ? s.bools : nullptr;
        l.flow_loops = t_lane_ ? s.loops : nullptr;
    }
    D3D12_GPU_VIRTUAL_ADDRESS draw = HeldConstants(kRootDraw, &c, sizeof(c));
    if (Latch(L().binds.roots[kRootDraw], draw)) L().cl->SetGraphicsRootConstantBufferView(kRootDraw, draw);
    if (Latch(L().binds.roots[kRootFetch], fetch)) L().cl->SetGraphicsRootConstantBufferView(kRootFetch, fetch);
}

// only the blocks the shader reads, swapped
void D3D12Backend::BindFloats(uint32_t root, const uint8_t* be, const uint64_t (&read)[2]) {
    constexpr uint32_t kBlock = 32;
    uint64_t(&held)[2] = L().const_held[root];
    bool same = L().const_gpu[root] && !(read[0] & ~held[0]) && !(read[1] & ~held[1]);
    const uint8_t*& bank = L().const_bank[root == kRootVsConsts ? 0 : 1];
    bool shared = same && t_lane_ && bank == be;
    for (uint32_t w = 0; w < 2 && same && !shared; w++) {
        for (uint64_t m = read[w]; m && same; m &= m - 1) {
            uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
            same = std::memcmp(L().const_last[root] + at, be + at, kBlock) == 0;
        }
    }
    if (!same) {
        // view base must lie inside the buffer
        uint32_t end = kBlock;
        if (read[0] | read[1]) {
            uint32_t hi = read[1] ? 128 - std::countl_zero(read[1]) : 64 - std::countl_zero(read[0]);
            end = hi * kBlock;
        }
        Alloc a = Upload(end, kCbAlign);
        for (uint32_t w = 0; w < 2; w++) {
            for (uint64_t m = read[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                SwapBlock(be + at, a.cpu + at);
                std::memcpy(L().const_last[root] + at, be + at, kBlock);
            }
        }
        held[0] = read[0];
        held[1] = read[1];
        L().const_gpu[root] = a.gpu;
    }
    bank = t_lane_ ? be : nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS gpu = L().const_gpu[root];
    if (Latch(L().binds.roots[root], gpu)) L().cl->SetGraphicsRootConstantBufferView(root, gpu);
}

// first: running out of descriptors starts a new heap
void D3D12Backend::BindViews(const State& s, const ShaderInfo& vs, const ShaderInfo& ps) {
    uint32_t* vs_samplers = L().draw_samplers[0];
    uint32_t* ps_samplers = L().draw_samplers[1];
    bool fresh = false;
    bool ps_made = false;
    uint32_t heap = sampler_switches_;
    uint32_t vs_views = BindTextures(s, vs, ShaderStage::Vertex, 1, kVsTextures, vs_samplers, fresh);
    uint32_t ps_views = BindTextures(s, ps, ShaderStage::Pixel, 0, kPsTextures, ps_samplers, ps_made);
    if (sampler_switches_ != heap) {
        vs_views = BindTextures(s, vs, ShaderStage::Vertex, 1, kVsTextures, vs_samplers, fresh);
    }
    const UploadChunks& ring = LaneRing();
    const UploadChunk& chunk = ring.list[ring.at];
    L().vertex_chunk = chunk.res.Get();
    if (fresh && L().still.vertices) {
        D3D12_SHADER_RESOURCE_VIEW_DESC raw = RawView(kStillBytes);
        dev_->CreateShaderResourceView(still_buffer_.Get(), &raw, ViewCpu(vs_views));
    } else if (fresh && L().direct) {
        D3D12_SHADER_RESOURCE_VIEW_DESC raw{};
        raw.Format = DXGI_FORMAT_R32_TYPELESS;
        raw.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        raw.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        raw.Buffer.NumElements = mem::kPhysicalSize / 4;
        raw.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        dev_->CreateShaderResourceView(guest_buf_.Get(), &raw, ViewCpu(vs_views));
    } else if (fresh && ring.at == 0 && OnRenderThread()) {
        uint32_t raw = kPsTextures + uint32_t(frame_ % kFrames);
        dev_->CopyDescriptorsSimple(1, ViewCpu(vs_views), CopyView(raw), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    } else if (fresh) {
        D3D12_SHADER_RESOURCE_VIEW_DESC raw = RawView(chunk.size);
        dev_->CreateShaderResourceView(L().vertex_chunk, &raw, ViewCpu(vs_views));
    }
    if (Latch(L().binds.roots[kRootVsViews], ViewGuest(vs_views).ptr)) {
        L().cl->SetGraphicsRootDescriptorTable(kRootVsViews, ViewGuest(vs_views));
    }
    if (Latch(L().binds.roots[kRootPsViews], ViewGuest(ps_views).ptr)) {
        L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(ps_views));
    }
}

D3D12_PRIMITIVE_TOPOLOGY_TYPE TopologyType(D3D12_PRIMITIVE_TOPOLOGY topo) {
    if (topo == D3D_PRIMITIVE_TOPOLOGY_POINTLIST) return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
    if (topo == D3D_PRIMITIVE_TOPOLOGY_LINELIST || topo == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP) {
        return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
    }
    return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
}

// Batches: recorded draws split over lanes on pool threads

std::vector<std::unique_ptr<D3D12Backend::Lane>> D3D12Backend::MakeLanes() {
    std::vector<std::unique_ptr<Lane>> lanes;
    for (uint32_t i = 0; i < kLanes; i++) {
        lanes.push_back(std::make_unique<Lane>());
        if (i) lanes.back()->chunk_size = kLaneChunk;
    }
    return lanes;
}

thread_local D3D12Backend::Lane* D3D12Backend::t_lane_ = nullptr;

void D3D12Backend::RecycleLanes() {
    uint32_t f = uint32_t(frame_ % kFrames);
    for (auto& lane : lanes_) {
        Recycle(lane->rings[f]);
        lane->upload_epoch++;
        if (lane->allocs[f]) lane->allocs[f]->Reset();
    }
    views_used_[f] = 0;
}

void D3D12Backend::Prepare(const State& s) {
    if (!s.vs || !s.consts || !s.fetch) return;
    static const ShaderInfo kNoPixelShader;
    constexpr uint32_t kTargetInfos = 6;
    std::array<uint32_t, 11> regs;
    for (uint32_t i = 0; i < kTargetInfos; i++) regs[i] = s.Reg(kRbSurfaceInfo + i);
    regs[6] = s.Reg(kPaScWindowScissorBr);
    regs[7] = s.Reg(kRbColorMask);
    regs[8] = s.Reg(kRbDepthControl);
    regs[9] = s.ps ? s.ps->info.exports : 0;
    regs[10] = std::bit_cast<uint32_t>(scale_);
    bool retargeted = !targets_prepared_ || regs != prepared_targets_;
    if (retargeted) {
        PipelineKey k;
        Bound b;
        BindTargets(s, s.ps ? s.ps->info : kNoPixelShader, k, b);
        prepared_targets_ = regs;
        targets_prepared_ = true;
    }
    if (!retargeted && s.fetch == prepared_fetch_ && s.vs == prepared_vs_ && s.ps == prepared_ps_) return;
    PrepareTextures(s, s.vs->info, ShaderStage::Vertex, kVsTextures);
    if (s.ps) PrepareTextures(s, s.ps->info, ShaderStage::Pixel, kPsTextures);
    prepared_fetch_ = s.fetch;
    prepared_vs_ = s.vs;
    prepared_ps_ = s.ps;
}

void D3D12Backend::PrepareTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots) {
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    for (uint32_t i = 0; i < used; i++) {
        const TextureBinding& b = info.textures[i];
        uint32_t fetch[6];
        ReadFetch(s, b.fetch, fetch);
        PreparedSlot& p = prepared_[stage == ShaderStage::Vertex ? 0 : 1][i];
        bool same_fetch = std::memcmp(p.fetch, fetch, sizeof(fetch)) == 0;
        if (p.binding == &b && p.heap == sampler_switches_ && same_fetch) {
            if (p.res) Transition(p.res, *p.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
            continue;
        }
        PreparedKey key;
        std::copy(fetch, fetch + 6, key.fetch);
        key.binding = &b;
        key.slot = (stage == ShaderStage::Vertex ? 0 : kPsTextures) + i;
        bool added = false;
        PreparedEntry* seen = FindPrepared(key, added);
        if (seen && !added && seen->slot.heap == sampler_switches_) {
            p = seen->slot;
            if (p.res) Transition(p.res, *p.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
            continue;
        }
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        ID3D12Resource* res = nullptr;
        D3D12_RESOURCE_STATES* state = nullptr;
        if (Resolved* r = FindResolved(t, b, stage, i)) {
            res = r->res.Get();
            state = &r->state;
        } else if (Texture* tex = FrameTexture(fetch, t)) {
            if (tex->swap) tex = tex->swap;
            res = tex->res.Get();
            state = &tex->state;
        }
        if (res) Transition(res, *state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        D3D12_SAMPLER_DESC d = SamplerDesc(b, fetch);
        SamplerRun(&d, 1);
        p.binding = &b;
        std::copy(fetch, fetch + 6, p.fetch);
        p.heap = sampler_switches_;
        p.res = res;
        p.state = state;
        if (seen) seen->slot = p;
    }
}

D3D12Backend::PreparedEntry* D3D12Backend::FindPrepared(const PreparedKey& k, bool& added) {
    constexpr size_t kMask = kPreparedEntries - 1;
    uint64_t h = reinterpret_cast<uintptr_t>(k.binding) ^ k.slot;
    for (uint32_t f : k.fetch) h = (h ^ f) * 0x9E3779B97F4A7C15ull;
    size_t at = size_t(h ^ (h >> 29)) & kMask;
    for (size_t probe = 0; probe < kPreparedEntries; probe++, at = (at + 1) & kMask) {
        PreparedEntry& e = prepared_batch_[at];
        if (e.generation != prepared_generation_) {
            e = {k, {}, prepared_generation_};
            added = true;
            return &e;
        }
        if (e.key == k) {
            added = false;
            return &e;
        }
    }
    return nullptr;
}

void D3D12Backend::ClearPrepared() {
    if (++prepared_generation_ != 0) return;
    for (PreparedEntry& e : prepared_batch_) e.generation = 0;
    prepared_generation_ = 1;
}

// pool thread; base: the caller's number for draw 0
void D3D12Backend::RecordLane(Lane& lane, size_t base, size_t first, size_t end, const DrawFinish& finish) {
    t_lane_ = &lane;
    lane.cl->Reset(lane.allocs[frame_ % kFrames].Get(), nullptr);
    Rebind();
    if (lane.unbinds != unbinds_) Unbind();
    lane.unbinds = unbinds_;
    lane.const_bank[0] = lane.const_bank[1] = nullptr;
    lane.flow_bools = lane.flow_loops = nullptr;
    for (size_t i = first; i < end; i++) {
        if (finish) finish(base + i);
        lane.still = batch_still_[i];
        Draw(*batch_[i].first, *batch_[i].second);
    }
    lane.cl->Close();
    t_lane_ = nullptr;
}

// 0 when too few draws or descriptors are left
size_t D3D12Backend::DrawOnLanes(size_t first, size_t left, const DrawSource& get, const DrawFinish& finish) {
    constexpr size_t kDrawViews = 1 + kVsTextures + kPsTextures;  // BindTextures' two tables
    size_t count = std::min<size_t>(left, kViewsPerFrame / kDrawViews);
    size_t lanes = std::min<size_t>(kLanes - 1, count / kLaneDraws);
    if (size_t threads = lane_pool_.Threads(); lanes > threads) lanes -= lanes % threads;
    if (lanes < 2 || !BatchesDraws()) return 0;
    batch_.resize(count);
    for (auto& stage : prepared_) std::fill(std::begin(stage), std::end(stage), PreparedSlot{});
    targets_prepared_ = false;
    prepared_fetch_ = nullptr;
    ClearPrepared();
    for (size_t i = 0; i < count; i++) {
        get(first + i, batch_[i].first, batch_[i].second);
        Prepare(*batch_[i].first);
    }
    // a lane can't wait for the GPU, so room for all first
    if (views_used_[frame_ % kFrames] + count * kDrawViews > kViewsPerFrame) Submit(true);
    batch_still_.resize(count);
    for (size_t i = 0; i < count; i++) {
        if (i + 8 < count) PrefetchDraw(batch_[i + 8].second);
        if (i + 4 < count) PrefetchDraw(batch_[i + 4].second->streams);
        const State& s = *batch_[i].first;
        batch_still_[i] = s.vs ? PlaceStill(*batch_[i].second, s.vs->info) : StillDraw{};
    }
    lane_pool_.Run(lanes, [&](size_t i) {
        RecordLane(*lanes_[i + 1], first, i * count / lanes, (i + 1) * count / lanes, finish);
    });
    ID3D12CommandList* lists[kLanes] = {};
    RunStillStores();
    L().cl->Close();
    lists[0] = L().cl.Get();
    for (size_t i = 0; i < lanes; i++) lists[i + 1] = lanes_[i + 1]->cl.Get();
    queue_->ExecuteCommandLists(UINT(lanes + 1), lists);
    L().cl->Reset(CurrentFrame().alloc.Get(), nullptr);
    Rebind();
    return count;
}

// a rest too short to split stays on the render thread
void D3D12Backend::DrawBatch(size_t count, const DrawSource& get, const DrawFinish& finish) {
    size_t first = 0;
    while (size_t taken = DrawOnLanes(first, count - first, get, finish)) first += taken;
    for (size_t i = first; i < count; i++) {
        const State* s = nullptr;
        const DrawArgs* a = nullptr;
        get(i, s, a);
        if (finish) finish(i);
        Draw(*s, *a);
    }
}

void D3D12Backend::Draw(const State& s, const DrawArgs& given) {
    auto skip = [&](const char* why) {
        if (cap_) CapSkip(cap_, cap_i_++, s, given, why);
    };
    if (!s.vs || !s.consts || !s.fetch) return skip("no shader or constants");
    if (!given.count) return skip("no vertices");
    if (Bits(s.Reg(kPaSuScModeCntl), 0, 2) == 3) return skip("both faces culled");
    DrawEnd draw_end{hooks_};
    DrawArgs edited;
    if (hooks_) {
        hooks_->BeginDraw(s);
        edited = given;
        if (!hooks_->Geometry(s, edited)) return skip("the game's hooks");
    }
    const DrawArgs& a = hooks_ ? edited : given;
    ShaderOptions vs_opt;
    std::copy(std::begin(s.link.export_map), std::end(s.link.export_map), vs_opt.export_map);
    vs_opt.sampler_heap = true;
    ShaderOptions ps_opt;
    ps_opt.sampler_heap = true;
    ps_opt.barycentrics = barycentrics_;
    ps_opt.vpos_reg = s.link.vpos_reg;
    ps_opt.alpha_test = Bits(s.Reg(kRbColorControl), 3, 1) && Bits(s.Reg(kRbColorControl), 0, 3) != 7;
    FetchOptions(s, s.vs->info, 0, vs_opt);
    if (s.ps) FetchOptions(s, s.ps->info, 1, ps_opt);
    if (hooks_) {
        PickVariants(s, vs_opt, ps_opt);
        TexFlags(s, s.vs->info, ShaderStage::Vertex, vs_opt.tex_flags);
        if (s.ps) TexFlags(s, s.ps->info, ShaderStage::Pixel, ps_opt.tex_flags);
    }
    RuntimeOptions runtime;
    runtime.Take(vs_opt, s.ps ? &ps_opt : nullptr);
    Variant* vs = EnsureVariant(s.vs, vs_opt);
    // depth only draw
    Variant* ps = s.ps ? EnsureVariant(s.ps, ps_opt) : nullptr;
    if (!vs || (s.ps && !ps)) {
        LeaveOut(s);
        return skip("shader still building or failed");
    }
    if (!vs->info.fetches.empty() && !a.streams) return skip("no vertex streams");
    static const ShaderInfo kNoPixelShader;
    const ShaderInfo& ps_info = ps ? ps->info : kNoPixelShader;
    bool exporting = vs->info.memexport || ps_info.memexport;
    D3D12_GPU_VIRTUAL_ADDRESS exports = exporting ? ExportBuffer(s) : 0;
    if (exporting && !exports) return skip("no memory export stream");
    if (!t_lane_) L().still = PlaceStill(a, s.vs->info);
    L().direct = !L().still.vertices && DirectStreams(a, vs->info);
    uint64_t room = DrawRoom(a, vs->info, L().still.vertices || L().direct);
    bool cut = L().bounds_cl && !hooks_ && IsVolume(s, a);
    if (cut) room += a.count * 4ull;
    RingRoom(room, 16);
    BindViews(s, vs->info, ps_info);

    PipelineKey k;
    k.vs = vs->key;
    k.ps = ps ? ps->key : 0;
    Bound bound;
    PipelineKey unbound = k;
    if (!BindTargets(s, ps_info, k, bound)) return skip("no target written");
    if (hooks_ && hooks_->Bound(*this, s, TargetsOf(bound))) {
        k = unbound;
        RingRoom(room, 16);
        BindViews(s, vs->info, ps_info);
        if (!BindTargets(s, ps_info, k, bound)) return skip("no target written");
    }
    if (cap_ && bound.rt && CapStep(bound.rt)) {
        BindViews(s, vs->info, ps_info);
        BindTargets(s, ps_info, k, bound);
    }
    if (cap_) cap_ds_ = bound.ds;
    FillKeyStates(s, bound.scale, k);
    // a point and a rectangle face either way
    if (a.prim == kPrimPointList || a.both_faces) k.su_mode &= ~3u;
    if (!k.ds_format) k.depth_control = 0;
    uint32_t stencil_ref = Bits(s.Reg(kRbStencilRefMask), 0, 8);
    if (hooks_) EditStates(*hooks_, s, k, stencil_ref);
    D3D12_PRIMITIVE_TOPOLOGY topo;
    uint32_t count = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    if (a.fences != L().draw_fences) {
        L().draw_fences = a.fences;
        L().upload_epoch++;
    }
    if (!UploadIndices(a, topo, count, min, max)) return skip("no indices");
    k.topology = TopologyType(topo);
    bool strip = topo == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP || topo == D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
    // strips restart at all-ones index
    if (strip && Bits(s.Reg(kPaSuScModeCntl), 21, 1)) k.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF;
    k.depth_bounds = cut && k.ds_format && CutVolume(s, a, presents_, L().cut);
    ID3D12PipelineState* pso = EnsurePipeline(k, *vs, ps, {&s, &bound});
    if (!pso && k.depth_bounds) {
        k.depth_bounds = 0;
        pso = EnsurePipeline(k, *vs, ps, {&s, &bound});
    }
    if (!pso) {
        Flag(bound, &Target::waited);
        return skip("pipeline still building or failed");
    }
    g_perf.draws++;
    Flag(bound, &Target::drawn);
    if (k.depth_bounds) {
        Alloc ib = Upload(size_t(count) * 4, 4);
        WriteIndices(L().cut, reinterpret_cast<uint32_t*>(ib.cpu));
        D3D12_INDEX_BUFFER_VIEW view{ib.gpu, UINT(count) * 4, DXGI_FORMAT_R32_UINT};
        L().cl->IASetIndexBuffer(&view);
    }

    DrawConstants c{};
    FillDrawConstants(s, bound, c);
    c.runtime = runtime;
    c.base_vertex = a.base_vertex;
    // radii in 12.4 fixed point
    if (a.prim == kPrimPointList) {
        uint32_t size = s.Reg(kPaSuPointSize);
        uint32_t limit = s.Reg(kPaSuPointMinmax);
        c.points = 1;
        c.point_size[0] = Bits(size, 16, 16) / 8.0f;
        c.point_size[1] = Bits(size, 0, 16) / 8.0f;
        c.point_limit[0] = Bits(limit, 0, 16) / 8.0f;
        c.point_limit[1] = Bits(limit, 16, 16) / 8.0f;
    }
    std::copy(std::begin(L().draw_samplers[0]), std::end(L().draw_samplers[0]), c.vs_samplers);
    std::copy(std::begin(L().draw_samplers[1]), std::end(L().draw_samplers[1]), c.ps_samplers);
    c.resolved_ps = L().draw_resolves[1].slots;
    c.resolve_shift = L().draw_resolves[1].shift;
    c.point_ps = L().draw_resolves[1].point;
    c.depth_ps = L().draw_resolves[1].depth;
    c.copies_ps = L().draw_resolves[1].copies;
    bool soft = WidenTaps(L().draw_resolves[1], ps_info.taps, bound.w, bound.h, c);
    if (bound.rt) {
        bound.rt->draws++;
        bound.rt->soft_draws += soft;
    }
    BindConstants(s, UploadStreams(a, vs->info, min, max), c, bound.rt, k.blend[0]);
    float view[4] = {0, 0, std::ceil(bound.w * bound.scale), std::ceil(bound.h * bound.scale)};
    D3D12_RECT sc = HostRect(GuestScissor(s, bound.w, bound.h), bound.scale);
    if (hooks_) hooks_->Viewport(s, bound.rt ? *bound.rt : *bound.ds, view, sc);
    D3D12_VIEWPORT vp{view[0], view[1], view[2], view[3], 0, 1};
    if (Latch(L().binds.viewport, vp)) L().cl->RSSetViewports(1, &vp);
    if (Latch(L().binds.scissor, sc)) L().cl->RSSetScissorRects(1, &sc);
    float blend[4];
    for (uint32_t i = 0; i < 4; i++) blend[i] = s.RegF(kRbBlendRed + i);
    if (ColourByConstantAlpha(k.blend)) blend[0] = blend[1] = blend[2] = blend[3];
    if (Latch(L().binds.blend, blend)) L().cl->OMSetBlendFactor(blend);
    if (Latch(L().binds.stencil_ref, stencil_ref)) L().cl->OMSetStencilRef(stencil_ref);
    if (Latch(L().binds.pso, pso)) L().cl->SetPipelineState(pso);
    if (Latch(L().binds.topology, topo)) L().cl->IASetPrimitiveTopology(topo);
    if (exports) L().cl->SetGraphicsRootUnorderedAccessView(kRootExports, exports);
    bool counted = cap_ && CapQuery();
    if (counted) L().cl->BeginQuery(cap_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, UINT(cap_counted_.size()));
    if (open_queries_) RunQueries(bound.ds ? *bound.ds : *bound.rt);
    if (k.depth_bounds) {
        for (const VolumePart& p : L().cut.parts) {
            L().bounds_cl->OMSetDepthBounds(p.near_z, p.far_z);
            L().cl->DrawIndexedInstanced(p.count, 1, p.first, 0, 0);
        }
    } else {
        L().cl->DrawIndexedInstanced(count, 1, 0, 0, 0);
    }
    if (counted) {
        L().cl->EndQuery(cap_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, UINT(cap_counted_.size()));
        cap_counted_.push_back(cap_i_);
    }
    L().binds.valid = true;
    if (cap_) {
        uint32_t rt = bound.rt ? bound.rt->surface.base : 0;
        uint32_t ds = bound.ds ? bound.ds->surface.base : 0;
        std::fprintf(cap_, "%04u draw prim %u count %u into %ux%u rt %u ds %u vs %016llx ps %016llx\n", cap_i_++,
                     a.prim, count, bound.w, bound.h, rt, ds, static_cast<unsigned long long>(k.vs),
                     static_cast<unsigned long long>(k.ps));
        CapState(s);
        if (c.wide_ps) std::fprintf(cap_, "     taps wide %08X blur %08X soft %u\n", c.wide_ps, c.blur_ps, soft);
        CapCode(cap_, cap_dir_, "vs", *s.vs);
        if (s.ps) CapCode(cap_, cap_dir_, "ps", *s.ps);
        CapShader(s.vs, vs_opt, k.vs);
        if (s.ps) CapShader(s.ps, ps_opt, k.ps);
        CapConstants("vs", s.consts, vs->info);
        CapConstants("ps", s.consts + kConstBytes, ps_info);
        CapStreams(a, vs->info, min, max);
        for (uint32_t i = 0; i < ps_info.textures.size(); i++) {
            uint32_t fetch[6];
            ReadFetch(s, ps_info.textures[i].fetch, fetch);
            xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
            bool resolve = FindResolved(t, ps_info.textures[i], ShaderStage::Pixel, i) != nullptr;
            std::fprintf(cap_, "     tex %u at %08X format %u %ux%u%s\n", i, t.base, uint32_t(t.format), t.width,
                         t.height, resolve ? " resolve" : "");
            CapFetch(fetch, t);
            if (!resolve) CapTexture(cap_dir_, t);
        }
        for (uint32_t i = 0; i < vs->info.textures.size(); i++) {
            uint32_t fetch[6];
            ReadFetch(s, vs->info.textures[i].fetch, fetch);
            xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
            bool resolve = FindResolved(t, vs->info.textures[i], ShaderStage::Vertex, i) != nullptr;
            std::fprintf(cap_, "     vtex %u fetch %u at %08X format %u %ux%u%s\n", i, vs->info.textures[i].fetch, t.base,
                         uint32_t(t.format), t.width, t.height, resolve ? " resolve" : "");
            CapFetch(fetch, t);
            if (!resolve) CapTexture(cap_dir_, t);
        }
    }
    if (!hooks_) return;
    last_draw_ = {&s, &k, vs, &ps_opt, bound.rt ? bound.rt : bound.ds, count};
    hooks_->Drawn(*this, s);
    last_draw_ = {};
}

// 0 for a draw without a stream
D3D12_GPU_VIRTUAL_ADDRESS D3D12Backend::ExportBuffer(const State& s) {
    ExportStream e = FindExportStream(s);
    if (!e.count) return 0;
    std::lock_guard lock(exports_lock_);
    Exports& x = exports_[e.base];
    if (x.buffer && x.buffer->GetDesc().Width < e.Bytes()) outgrown_exports_.push_back(std::move(x.buffer));
    if (!x.buffer) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0};
        D3D12_RESOURCE_DESC bd = BufferDesc(std::max<uint64_t>(std::bit_ceil(e.Bytes()), 1 << 16));
        bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                   nullptr, IID_PPV_ARGS(&x.buffer));
        if (FAILED(hr) || FAILED(x.buffer->Map(0, nullptr, reinterpret_cast<void**>(&x.map)))) {
            LOGE("D3D12: no buffer for %u memory exports", e.count);
            x.buffer.Reset();
            return 0;
        }
        std::memset(x.map, kExportUnwritten, size_t(bd.Width));
    }
    x.stream = e;
    x.pending = true;
    return x.buffer->GetGPUVirtualAddress();
}

void D3D12Backend::ReadExports(uint32_t) {
    Kick();
    WaitFence(fence_value_);
    for (auto& [base, x] : exports_) {
        if (!x.pending) continue;
        uint32_t written = PackExports(x.stream, x.map);
        if (cap_) CapExports(cap_, cap_i_++, x.stream, written);
        std::memset(x.map, kExportUnwritten, x.stream.Bytes());
        x.pending = false;
    }
    outgrown_exports_.clear();
}

// whole clears also clear targets in the same EDRAM range
void D3D12Backend::Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
                         const Rect* rect) {
    g_perf.clears++;
    uint32_t height = TargetHeight(s);
    uint32_t width = TargetWidth(s);
    Rect r = GuestScissor(s, width, height);
    if (hooks_) rect = hooks_->Clear(s, rect);
    if (rect) {
        r = {std::max(r.x1, rect->x1), std::max(r.y1, rect->y1), std::min(r.x2, rect->x2), std::min(r.y2, rect->y2)};
    }
    if (r.x1 >= r.x2 || r.y1 >= r.y2) return;
    bool whole = r.x1 == 0 && r.y1 == 0 && r.x2 == int32_t(width) && r.y2 == int32_t(height);
    if (cap_) {
        std::fprintf(cap_, "%04u clear flags %X colour %g %g %g %g z %g stencil %u rect %d %d %d %d\n", cap_i_++, flags,
                     color[0], color[1], color[2], color[3], z, stencil, r.x1, r.y1, r.x2, r.y2);
        CapState(s);
    }
    auto clear = [&](Target* t, uint32_t which) {
        if (!t) return;
        if (cap_ && !t->depth) CapStep(t);
        D3D12_RECT host = HostRect(r, t->scale);
        ClearTarget(*t, which, color, z, uint8_t(stencil), whole ? nullptr : &host, whole ? 0 : 1);
        if (whole) ClearSpan(*t, which, color, z, uint8_t(stencil));
    };
    for (uint32_t i = 0; i < 4; i++) {
        if (flags >> i & 1) clear(ColorTarget(s, i, height), 1u << i);
    }
    if (flags & (kClearZ | kClearStencil)) clear(DepthTarget(s, height), flags & (kClearZ | kClearStencil));
}

// integer formats the host holds as floats
struct IntegerTexels {
    DXGI_FORMAT host;  // the format's own
    DXGI_FORMAT held = DXGI_FORMAT_UNKNOWN;
    uint32_t bits;
};
constexpr IntegerTexels kIntegerTexels[] = {
    {DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R32_FLOAT, 8},
    {DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R32G32_FLOAT, 8},
    {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT, 8},
    {DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R32_FLOAT, 16},
    {DXGI_FORMAT_R16G16_UNORM, DXGI_FORMAT_R32G32_FLOAT, 16},
    {DXGI_FORMAT_R16G16B16A16_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT, 16},
};

// host format and the resolve shader's ints
bool IntegerResolve(const ResolveArgs& r, DXGI_FORMAT& held, float ints[4]) {
    if (r.dst_number < 2) return false;
    DXGI_FORMAT host = xenos::Info(xenos::TexFormat(r.dst_format)).host;
    for (const IntegerTexels& e : kIntegerTexels) {
        if (e.host != host) continue;
        bool is_signed = r.dst_number == 3;
        float top = std::exp2(float(is_signed ? e.bits - 1 : e.bits));
        held = e.held;
        ints[0] = is_signed ? -top : 0;
        ints[1] = top - 1;
        ints[2] = std::exp2(float(r.dst_exp_adjust));
        return true;
    }
    return false;
}

// held on the host, read in place of guest memory
void D3D12Backend::Resolve(const State& s, const ResolveArgs& r) {
    g_perf.resolves++;
    resolves_++;
    uint32_t height = std::max<uint32_t>(TargetHeight(s), uint32_t(r.rect.y2));
    Target* src = r.source < 4 ? ColorTarget(s, r.source, height) : DepthTarget(s, height);
    if (src) ApplySpanClear(*src);
    const xenos::FormatInfo& fi = xenos::Info(xenos::TexFormat(r.dst_format));
    bool copies = src && (!hooks_ || hooks_->Resolving(*this, s, *src, r));
    if (src && cap_) {
        std::fprintf(cap_, "%04u resolve %s %u to %08X format %u\n", cap_i_, src->depth ? "depth" : "colour",
                     src->surface.base, r.dst_base, r.dst_format);
        std::fprintf(cap_, "     rect %d %d %d %d at %d %d bias %d clear %X colour %g %g %g %g z %g\n", r.rect.x1,
                     r.rect.y1, r.rect.x2, r.rect.y2, r.dst_x, r.dst_y, r.exp_bias, r.clear, r.clear_color[0],
                     r.clear_color[1], r.clear_color[2], r.clear_color[3], r.clear_z);
        CapState(s);
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_resolve_%08X", cap_i_++, r.dst_base);
        CapSave(*src, name, 1);
    }
    // its draws all waited on a shader: keep the texture
    bool fresh = copies && (src->drawn || !src->waited);
    if (src) {
        src->drawn = false;
        src->waited = false;
    }
    if (fresh && fi.block == 1 && fi.convert != xenos::Convert::Unsupported && r.dst_level < r.dst_levels) {
        uint32_t w = std::max(r.dst_pitch, 1u);
        uint32_t h = std::max(r.dst_height, 1u);
        if (!src->depth && LookupResolve(w, h)) shrunk_.Lookup(TargetMapKey(src->surface, false, src->width, 0));
        DXGI_FORMAT host = fi.host;
        float ints[4] = {};
        IntegerResolve(r, host, ints);
        if (RawResolve(s, r, *src)) host = src->fmt;
        Resolved& dst = EnsureResolved(ResolvedKey(r.dst_base, src->key), host, w, h,
                                       ResolveScale(w, h, r.rect, src->depth, src->scale), r.dst_faces, r.dst_levels);
        if (dst.copied != -1) resolved_changed_ = true;
        dst.copied = -1;
        dst.guest_bytes = w * h * fi.bytes * r.dst_faces;
        dst.written = resolves_;
        dst.used = presents_;
        dst.half_centres = Bits(s.Reg(kPaSuVtxCntl), 0, 1);
        dst.soft = src->draws && src->soft_draws == src->draws;
        src->draws = 0;
        src->soft_draws = 0;
        if (dst.res) CopyResolve(*src, dst, r);
        if (std::exchange(resolved_changed_, false)) Unbind();
        if (dst.res && hooks_) hooks_->Resolved(*this, s, *src, r);
        if (cap_ && dst.res) CapRaw(dst, std::to_string(cap_i_ - 1) + "_raw_" + std::to_string(r.dst_base));
        auto read = cpu_reads_.find(r.dst_base);
        if (read != cpu_reads_.end()) ReadBackResolve(read->second, dst);
    } else if (fresh) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D12: resolve to format %u left out", r.dst_format);
    }
    // only the copied rect is cleared (tile by tile resolves)
    if (src && r.clear) {
        const Rect& c = r.rect;
        bool whole = c.x1 <= 0 && c.y1 <= 0 && c.x2 >= int32_t(TargetWidth(s)) && c.y2 >= int32_t(height);
        D3D12_RECT host = HostRect(c, src->scale);
        uint8_t stencil = uint8_t(r.clear_stencil);
        ClearTarget(*src, r.clear, r.clear_color, r.clear_z, stencil, whole ? nullptr : &host, whole ? 0 : 1);
        if (whole) ClearSpan(*src, r.clear, r.clear_color, r.clear_z, stencil);
    }
}

bool Fits(const Resolved& r, DXGI_FORMAT format, uint32_t w, uint32_t h, uint32_t faces, uint32_t levels, float scale) {
    return r.res && r.format == format && r.width == w && r.height == h && r.faces == faces && r.levels == levels &&
           r.scale == scale;
}

// formats and sizes that share an address keep their textures
Resolved& D3D12Backend::EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                                       uint32_t faces, uint32_t levels) {
    constexpr size_t kSpares = 16;  // a downsample chain resolving each of its sizes to one address
    Resolved& dst = resolved_[key];
    if (Fits(dst, format, w, h, faces, levels, scale)) return dst;
    resolved_changed_ = true;
    for (auto it = spare_resolved_.find(key); it != spare_resolved_.end() && it->first == key;) {
        auto next = std::next(it);
        if (it->second.scale != scale_ && it->second.scale != 1) {
            DropSpare(it);
        } else if (Fits(it->second, format, w, h, faces, levels, scale)) {
            std::swap(dst, it->second);
            return dst;
        }
        it = next;
    }
    if (dst.res) {
        if (spare_resolved_.count(key) == kSpares) DropSpare(spare_resolved_.find(key));
        spare_resolved_.emplace(key, std::move(dst));
        dst = {};
    }
    if (!free_rtv_.empty()) {
        dst.view = free_rtv_.back();
        free_rtv_.pop_back();
    }
    dst.format = format;
    dst.width = w;
    dst.height = h;
    dst.faces = faces;
    dst.levels = levels;
    dst.scale = scale;
    uint32_t hw = uint32_t(std::ceil(w * scale));
    uint32_t hh = uint32_t(std::ceil(h * scale));
    D3D12_RESOURCE_DESC d = TextureDesc(format, hw, hh, faces, levels);
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    dst.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    bool place = levels == 1;  // the view clears the first level only
    if (place) {
        dst.res = PlaceTarget(d, dst.state, nullptr);
    } else {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, dst.state, nullptr, IID_PPV_ARGS(&dst.res));
    }
    if (!dst.res) return dst;
    dev_->CreateRenderTargetView(dst.res.Get(), nullptr, Rtv(dst.view));
    float black[4] = {};
    if (place) L().cl->ClearRenderTargetView(Rtv(dst.view), black, 0, nullptr);
    return dst;
}

void D3D12Backend::DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it) {
    Release(it->second.res);
    free_rtv_.push_back(it->second.view);
    spare_resolved_.erase(it);
}

void D3D12Backend::DropResolved(uint32_t base) {
    std::erase_if(resolved_, [&](auto& entry) {
        Resolved& r = entry.second;
        if (uint32_t(entry.first) != base) return false;
        if (r.res) {
            Release(r.res);
            free_rtv_.push_back(r.view);
        }
        return true;
    });
    for (auto it = spare_resolved_.begin(); it != spare_resolved_.end();) {
        auto next = std::next(it);
        if (uint32_t(it->first) == base) DropSpare(it);
        it = next;
    }
    Unbind();
}

// long unused and lost on the console too
void D3D12Backend::ReleaseUnused() {
    auto unused = [&](uint64_t used) { return presents_ - used > kKeptUnused; };
    auto let_go = [&](Resolved& r) {
        Release(std::move(r.res));
        free_rtv_.push_back(r.view);
    };
    std::erase_if(spare_resolved_, [&](auto& entry) {
        if (!unused(entry.second.used)) return false;
        let_go(entry.second);
        return true;
    });
    std::erase_if(resolved_, [&](auto& entry) {
        auto& [key, r] = entry;
        if (!r.res || !unused(r.used) || !Overwritten(resolved_, uint32_t(key), r)) return false;
        let_go(r);
        return true;
    });
    auto tiles = [&](const Target& t) { return SpanTiles(t); };
    std::erase_if(targets_, [&](auto& entry) {
        Target& t = entry.second;
        if (!unused(t.used) || !DrawnOver(targets_, t, tiles)) return false;
        ReleasePicture(t.copy);
        ReleasePicture(t.stencil);
        span_clears_.erase(&t);
        Release(std::move(t.res));
        (t.depth ? free_dsv_ : free_rtv_).push_back(t.view);
        return true;
    });
    // views are keyed by texture address
    if (ReleaseTextures(textures_, presents_, GuestBytes, [&](Texture& t) { Release(std::move(t.res)); })) {
        texture_views_.clear();
        texture_view_resets_++;
    }
}

// D3DX copies through guest memory: kept like the resolve
void D3D12Backend::Copy(const CopyArgs& c) {
    xenos::TextureFetch src = xenos::DecodeTextureFetch(c.src);
    xenos::TextureFetch dst = xenos::DecodeTextureFetch(c.dst);
    if (!dst.base) {
        LatchCpuRead(c.src);
        return;
    }
    // CPU wrote dst: guest memory holds it again
    if (!src.base) {
        DropResolved(dst.base);
        if (auto read = cpu_reads_.find(dst.base); read != cpu_reads_.end()) {
            Resolved& title_copy = read->second.title_copy;
            if (title_copy.res) {
                Release(std::move(title_copy.res));
                free_rtv_.push_back(title_copy.view);
            }
            cpu_reads_.erase(read);
        }
        return;
    }
    if (dst.mip_min || src.base == dst.base) return;
    std::vector<uint64_t> keys;
    for (auto& [key, r] : resolved_) {
        if (uint32_t(key) == src.base && !src.mip_min && r.res) keys.push_back(key >> 32);
    }
    const xenos::FormatInfo& fi = xenos::Info(dst.format);
    if (keys.empty() || fi.convert == xenos::Convert::Unsupported) {
        DropResolved(dst.base);
        return;
    }
    // BC destination held uncompressed
    DXGI_FORMAT host = fi.block > 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : fi.host;
    Rect from = c.src_rect;
    if (from.x2 <= from.x1 || from.y2 <= from.y1) from = {0, 0, int32_t(src.width), int32_t(src.height)};
    Rect to = c.dst_rect;
    if (to.x2 <= to.x1 || to.y2 <= to.y1) to = {0, 0, int32_t(dst.width), int32_t(dst.height)};
    for (uint64_t key : keys) {
        Resolved& in = resolved_[ResolvedKey(src.base, key)];
        Resolved& out = EnsureResolved(ResolvedKey(dst.base, key), host, dst.width, dst.height, in.scale);
        if (out.copied != int32_t(dst.format)) resolved_changed_ = true;
        out.copied = int32_t(dst.format);
        out.written = resolves_;
        out.used = presents_;
        if (out.res) CopyResolved(in, out, from, to);
        if (std::exchange(resolved_changed_, false)) Unbind();
    }
}

// as D3DX's linear and box filters
void D3D12Backend::CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst) {
    Transition(from.res.Get(), from.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    Transition(to.res.Get(), to.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = Rtv(to.view);
    L().cl->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    float ts = to.scale;
    float dw = (dst.x2 - dst.x1) * ts;
    float dh = (dst.y2 - dst.y1) * ts;
    D3D12_VIEWPORT vp{dst.x1 * ts, dst.y1 * ts, dw, dh, 0, 1};
    D3D12_RECT sc{0, 0, LONG(std::ceil(to.width * ts)), LONG(std::ceil(to.height * ts))};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    float w = float(from.width);
    float h = float(from.height);
    float uv[4] = {src.x1 / w, src.y1 / h, (src.x2 - src.x1) / w, (src.y2 - src.y1) / h};
    Blit(from.res.Get(), from.format, uv, to.format);
}

// lock: resolves read back from now on
void D3D12Backend::LatchCpuRead(const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool held_as_is = fi.convert == xenos::Convert::None || fi.convert == xenos::Convert::kDepth24Float;
    bool same_bytes = fi.block == 1 && held_as_is && fi.host_bytes == fi.bytes;
    if (!t.base || t.mip_min || t.dimension != xenos::Dimension::D2 || !same_bytes) return;
    std::memcpy(cpu_reads_[t.base].fetch, fetch, sizeof(CpuRead::fetch));
}

// at title size; null when no target can be made
Resolved* D3D12Backend::ShrinkForRead(CpuRead& read, Resolved& from) {
    Resolved& title_copy = read.title_copy;
    bool fits = title_copy.res && title_copy.format == from.format && title_copy.width == from.width && title_copy.height == from.height;
    if (!fits) {
        if (title_copy.res) {
            Release(std::move(title_copy.res));
        } else if (!free_rtv_.empty()) {
            title_copy.view = free_rtv_.back();
            free_rtv_.pop_back();
        } else {
            return nullptr;
        }
        title_copy.format = from.format;
        title_copy.width = from.width;
        title_copy.height = from.height;
        D3D12_RESOURCE_DESC d = TextureDesc(from.format, from.width, from.height, 1);
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        title_copy.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, title_copy.state, nullptr,
                                                 IID_PPV_ARGS(&title_copy.res)))) {
            return nullptr;
        }
        dev_->CreateRenderTargetView(title_copy.res.Get(), nullptr, Rtv(title_copy.view));
    }
    Transition(from.res.Get(), from.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    Transition(title_copy.res.Get(), title_copy.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = Rtv(title_copy.view);
    L().cl->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(title_copy.width), float(title_copy.height), 0, 1};
    D3D12_RECT sc{0, 0, LONG(title_copy.width), LONG(title_copy.height)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    // the host texture is rounded up to whole texels
    D3D12_RESOURCE_DESC host = from.res->GetDesc();
    float uv[4] = {0, 0, from.width * from.scale / float(host.Width), from.height * from.scale / float(host.Height)};
    Blit(from.res.Get(), from.format, uv, title_copy.format);
    return &title_copy;
}

// skipped when the GPU is a whole ring behind
void D3D12Backend::ReadBackResolve(CpuRead& read, Resolved& resolve) {
    uint32_t slot = read.next;
    xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
    if (read.fence[slot] || !resolve.res || xenos::Info(t.format).host != resolve.format) return;
    Resolved* shrunk = resolve.scale != 1 && resolve.faces == 1 ? ShrinkForRead(read, resolve) : nullptr;
    Resolved& from = shrunk ? *shrunk : resolve;
    D3D12_RESOURCE_DESC rd = from.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT64 bytes = 0;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &bytes);
    ComPtr<ID3D12Resource>& buffer = read.buffer[slot];
    if (buffer && buffer->GetDesc().Width < bytes) Release(std::move(buffer));
    if (!buffer) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
        HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                   nullptr, IID_PPV_ARGS(&buffer));
        if (FAILED(hr)) return;
    }
    Transition(from.res.Get(), from.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION to{buffer.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    to.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION texels{from.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    L().cl->CopyTextureRegion(&to, 0, 0, 0, &texels, nullptr);
    read.fence[slot] = fence_value_ + 1;
    read.row_pitch[slot] = fp.Footprint.RowPitch;
    read.scale[slot] = from.scale;
    read.next = (slot + 1) % kReadSlots;
}

void WriteTexels(const uint8_t* p, uint32_t row_pitch, float scale, const xenos::TextureFetch& t) {
    uint32_t bytes = xenos::Info(t.format).bytes;
    uint32_t log2 = uint32_t(std::countr_zero(bytes));
    // the host holds 20e4 depth as 32 bit floats
    bool depth = xenos::Info(t.format).convert == xenos::Convert::kDepth24Float;
    xenos::Level l = xenos::Levels(t)[0];
    uint8_t* memory = const_cast<uint8_t*>(Guest(l.address));
    uint32_t w = std::min(t.width, l.pitch_blocks);
    uint32_t h = std::min(t.height, l.rows_blocks);
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t* row = p + size_t((y + 0.5f) * scale) * row_pitch;
        for (uint32_t x = 0; x < w; x++) {
            uint8_t texel[16];
            std::memcpy(texel, row + size_t((x + 0.5f) * scale) * bytes, bytes);
            if (depth) {
                float d;
                std::memcpy(&d, texel, 4);
                uint32_t v = xenos::Depth24FloatBits(d) << 8;
                std::memcpy(texel, &v, 4);
            }
            xenos::SwapEndian(texel, bytes, t.endian);
            uint32_t index = t.tiled ? xenos::TiledOffset2D(x, y, l.pitch_blocks, log2) : y * l.pitch_blocks + x;
            std::memcpy(memory + (size_t(index) << log2), texel, bytes);
        }
    }
}

void D3D12Backend::LandCpuReads() {
    uint64_t done = fence_->GetCompletedValue();
    for (auto& [base, read] : cpu_reads_) {
        xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
        for (uint32_t i = 0; i < kReadSlots; i++) {
            uint32_t slot = (read.next + i) % kReadSlots;
            if (!read.fence[slot] || read.fence[slot] > done) continue;
            read.fence[slot] = 0;
            uint8_t* p = nullptr;
            if (FAILED(read.buffer[slot]->Map(0, nullptr, reinterpret_cast<void**>(&p)))) continue;
            WriteTexels(p, read.row_pitch[slot], read.scale[slot], t);
            D3D12_RANGE none{0, 0};
            read.buffer[slot]->Unmap(0, &none);
        }
    }
}

void D3D12Backend::CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r) {
    bool ms = src.samples > 1;
    ID3D12PipelineState* pso = EnsureResolvePipeline(dst.format, ms);
    if (!pso) return;
    uint32_t views = AllocViews(kPsTextures);
    NullViews(views + 1, kPsTextures - 1);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = src.depth ? kDepthRead : ReadFormat(src);
    v.ViewDimension = ms ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (r.swap && !src.depth) v.Shader4ComponentMapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(2, 1, 0, 3);
    v.Texture2D.MipLevels = 1;
    Transition(src.res.Get(), src.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    dev_->CreateShaderResourceView(src.res.Get(), &v, ViewCpu(views));
    Transition(dst.res.Get(), dst.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    float ss = src.scale;
    float ds = dst.scale;
    float k = ss / ds;
    Rect span{r.dst_x, r.dst_y, r.dst_x + r.rect.x2 - r.rect.x1, r.dst_y + r.rect.y2 - r.rect.y1};
    D3D12_RECT to = HostRect(span, ds);
    float bias = src.depth ? 1.0f : std::exp2(float(r.exp_bias));
    // HeldResolve: middle host texel of each title texel
    float sx = r.rect.x1 * ss + (to.left - r.dst_x * ds) * k;
    float sy = r.rect.y1 * ss + (to.top - r.dst_y * ds) * k;
    float sw = (to.right - to.left) * k;
    float sh = (to.bottom - to.top) * k;
    DXGI_FORMAT held = DXGI_FORMAT_UNKNOWN;
    float ints[4] = {};
    if (!src.depth) IntegerResolve(r, held, ints);
    // 2 cuts depth to the 20e4 of a k_24_8_FLOAT texture
    float depth = src.depth ? 1.0f : 0.0f;
    if (src.depth && xenos::TexFormat(r.dst_format) == xenos::TexFormat::k_24_8_FLOAT) depth = 2;
    if (g_title_depth) depth = -depth;
    float cb[12] = {sx, sy, sw, sh, float(src.samples), depth, 0, bias,
                    ints[0], ints[1], ints[2], ints[3]};
    D3D12_GPU_VIRTUAL_ADDRESS addr = UploadConstants(cb, sizeof(cb));
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = Rtv(dst.view);
    if (dst.faces > 1 || dst.levels > 1) {
        D3D12_RENDER_TARGET_VIEW_DESC one{};
        one.Format = dst.format;
        one.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        one.Texture2DArray.MipSlice = r.dst_level;
        one.Texture2DArray.FirstArraySlice = r.dst_face;
        one.Texture2DArray.ArraySize = 1;
        dev_->CreateRenderTargetView(dst.res.Get(), &one, rtv);
    }
    L().cl->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    D3D12_VIEWPORT vp{float(to.left), float(to.top), float(to.right - to.left), float(to.bottom - to.top), 0, 1};
    LONG level_w = std::max(LONG(std::ceil(dst.width * ds)) >> r.dst_level, 1L);
    LONG level_h = std::max(LONG(std::ceil(dst.height * ds)) >> r.dst_level, 1L);
    D3D12_RECT sc{0, 0, level_w, level_h};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootVsConsts, addr);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, addr);
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);
    UnbindDraw();
}


void D3D12Backend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = std::max<LONG>(rc.right - rc.left, 1);
    uint32_t h = std::max<LONG>(rc.bottom - rc.top, 1);
    bool hdr = hdr_.on && app::Get().hdr_output;
    if (w == swap_w_ && h == swap_h_ && hdr == hdr_want_) return;
    Submit(true);
    for (auto& b : bb_) b.Reset();
    hdr_want_ = hdr;
    hdr_out_ = hdr && ResizeBackBuffers(w, h, kHdr10Format, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
    if (!hdr_out_) ResizeBackBuffers(w, h, kSwapFormat, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    if (hdr && !hdr_out_) LOGR("Display HDR: the swap chain can't show HDR10, SDR it is");
    for (int i = 0; i < kFrames; i++) {
        swap_->GetBuffer(i, IID_PPV_ARGS(&bb_[i]));
        dev_->CreateRenderTargetView(bb_[i].Get(), nullptr, Rtv(kRtvCount + i));
    }
    swap_w_ = w;
    swap_h_ = h;
}

// false when the swap chain can't present in that colour space
bool D3D12Backend::ResizeBackBuffers(uint32_t w, uint32_t h, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE space) {
    UINT flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    if (FAILED(swap_->ResizeBuffers(kFrames, w, h, fmt, flags))) return false;
    UINT support = 0;
    swap_->CheckColorSpaceSupport(space, &support);
    if (!(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) return false;
    return SUCCEEDED(swap_->SetColorSpace1(space));
}

// HDR10's frame and overlay targets at the back buffers' size
bool D3D12Backend::EnsureOutTargets() {
    if (out_[0] && out_[1] && out_w_ == swap_w_ && out_h_ == swap_h_) return true;
    for (auto& o : out_) {
        if (o) Release(std::move(o));
    }
    out_w_ = swap_w_;
    out_h_ = swap_h_;
    const DXGI_FORMAT formats[kOutTargets] = {kOutFrameFormat, kSwapFormat};
    for (uint32_t i = 0; i < kOutTargets; i++) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC d = TextureDesc(formats[i], swap_w_, swap_h_);
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        out_state_[i] = D3D12_RESOURCE_STATE_RENDER_TARGET;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, out_state_[i], nullptr,
                                                 IID_PPV_ARGS(&out_[i])))) {
            LOGE("D3D12: no %ux%u HDR10 output target", swap_w_, swap_h_);
            return false;
        }
        dev_->CreateRenderTargetView(out_[i].Get(), nullptr, Rtv(kOutRtv + i));
    }
    return true;
}

// the frame over the window at FrameAspect, bars around it
void D3D12Backend::BlitToSwap(ID3D12Resource* src, D3D12_RESOURCE_STATES& state, DXGI_FORMAT fmt, UINT mapping,
                              float w, float h, DXGI_FORMAT rtv) {
    ID3D12PipelineState* pso = EnsureResolvePipeline(rtv, false, true);
    if (!pso) return;
    FrameBox at = FitFrame(swap_w_, swap_h_);
    uint32_t views = AllocViews(kPsTextures);
    NullViews(views + 1, kPsTextures - 1);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = fmt;
    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = mapping;
    v.Texture2D.MipLevels = 1;
    Transition(src, state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    dev_->CreateShaderResourceView(src, &v, ViewCpu(views));
    float cb[24 + 256 * 4] = {0, 0, ShownSize(w, at.w), ShownSize(h, at.h), 1};
    FrameColour(cb + 12);
    if (gamma_[255 * 4] != 0) {
        std::memcpy(cb + 24, gamma_, sizeof(gamma_));
    } else {
        for (uint32_t i = 0; i < 256; i++) cb[24 + i * 4] = cb[25 + i * 4] = cb[26 + i * 4] = float(i) / 255;
    }
    D3D12_GPU_VIRTUAL_ADDRESS addr = UploadConstants(cb, sizeof(cb));
    D3D12_VIEWPORT vp{at.x, at.y, at.w, at.h, 0, 1};
    D3D12_RECT sc{0, 0, LONG(swap_w_), LONG(swap_h_)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootVsConsts, addr);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, addr);
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsSamplers, LinearSamplers());
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);
    Unbind();
}

void D3D12Backend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    app::PrepareUiAtlas();
    ImGui_ImplDX12_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    app::DrawAchievementPopup();
    ImGui::Render();
    ID3D12DescriptorHeap* uh[] = {ui_heap_.Get()};
    L().cl->SetDescriptorHeaps(1, uh);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), L().cl.Get());
}

// null: nothing in place of the front buffer
const Pic* D3D12Backend::HookedFrame(const xenos::TextureFetch& t) {
    return hooks_ ? static_cast<const Pic*>(hooks_->Frame(*this, FindResolve(t.base))) : nullptr;
}

// the front buffer or its stand-in
void D3D12Backend::DrawFront(const xenos::TextureFetch& t, const Pic* shown, DXGI_FORMAT rtv) {
    if (shown) {
        BlitToSwap(shown->res, *shown->state, shown->read, ComponentMapping(t), float(shown->w), float(shown->h), rtv);
        return;
    }
    auto resolved = resolved_.find(ResolvedKey(t.base, 0));
    if (resolved != resolved_.end()) {
        Resolved& r = resolved->second;
        r.used = presents_;
        BlitToSwap(r.res.Get(), r.state, r.format, ComponentMapping(t), r.width * r.scale,
                   r.height * r.scale, rtv);
    } else if (Texture* tex = EnsureTexture(t)) {
        BlitToSwap(tex->res.Get(), tex->state, tex->format, ComponentMapping(t), float(t.width), float(t.height), rtv);
    }
}

// frame and overlay apart, then both into the back buffer
void D3D12Backend::PresentHdr(const xenos::TextureFetch& t, const Pic* shown, D3D12_CPU_DESCRIPTOR_HANDLE bb) {
    D3D12_CPU_DESCRIPTOR_HANDLE frame = Rtv(kOutRtv);
    D3D12_CPU_DESCRIPTOR_HANDLE panel = Rtv(kOutRtv + 1);
    float black[4] = {0, 0, 0, 1};
    float clear[4] = {0, 0, 0, 0};
    for (uint32_t i = 0; i < kOutTargets; i++) {
        Transition(out_[i].Get(), out_state_[i], D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    L().cl->ClearRenderTargetView(frame, black, 0, nullptr);
    L().cl->ClearRenderTargetView(panel, clear, 0, nullptr);
    L().cl->OMSetRenderTargets(1, &frame, FALSE, nullptr);
    DrawFront(t, shown, kOutFrameFormat);
    if (g_screenshot.exchange(false)) SaveSwap(out_[0].Get(), out_state_[0]);
    L().cl->OMSetRenderTargets(1, &panel, FALSE, nullptr);
    RenderUi();
    Begin();  // RenderUi left ImGui's heap and root signature bound
    float c[8] = {hdr_.paper, hdr_.peak};
    PassInfo p;
    p.hlsl = kHdr10Hlsl;
    p.ps = "hdr10";
    p.constants = c;
    p.bytes = sizeof(c);
    const DXGI_FORMAT formats[kOutTargets] = {kOutFrameFormat, kSwapFormat};
    Pic in[kOutTargets];
    for (uint32_t i = 0; i < kOutTargets; i++) {
        in[i].res = out_[i].Get();
        in[i].state = &out_state_[i];
        in[i].read = formats[i];
        p.in[i] = &in[i];
    }
    DrawPass(p, bb, swap_w_, swap_h_, kHdr10Format, 1);
}

void D3D12Backend::ShowFrame(const xenos::TextureFetch& t) {
    const Pic* shown = HookedFrame(t);
    uint32_t bi = swap_->GetCurrentBackBufferIndex();
    D3D12_RESOURCE_STATES bs = D3D12_RESOURCE_STATE_PRESENT;
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Rtv(kRtvCount + bi);
    float black[4] = {0, 0, 0, 1};
    L().cl->ClearRenderTargetView(rh, black, 0, nullptr);
    if (hdr_out_ && EnsureOutTargets()) {
        PresentHdr(t, shown, rh);
    } else {
        L().cl->OMSetRenderTargets(1, &rh, FALSE, nullptr);
        DrawFront(t, shown, kSwapFormat);
        if (g_screenshot.exchange(false)) {
            SaveSwap(bb_[bi].Get(), bs);
            L().cl->OMSetRenderTargets(1, &rh, FALSE, nullptr);
        }
        RenderUi();
    }
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_PRESENT);
    Submit(false);
    app::Pace();  // fps cap right before present
    bool vsync = app::Get().vsync;
    HRESULT hr = swap_->Present(vsync ? 1 : 0, !vsync && tearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
    app::Presented();
    if (FAILED(hr) && !std::exchange(present_failed_, true)) {
        uint32_t why = uint32_t(dev_->GetDeviceRemovedReason());
        LOGE("D3D12: present failed %08X, device removed for %08X", uint32_t(hr), why);
    }
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) lost_ = true;
}

void D3D12Backend::Present(const uint32_t front[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(front);
    if (cap_) {
        FinishCapture(t);
    } else if (g_capture.exchange(false)) {
        StartCapture();
    }
    hdr_ = UpdateHdrDisplay();
    ResizeSwap();
    ShowFrame(t);
    latency::Submitted(latency_fence_, CurrentFrame().fence);

    for (auto& lane : lanes_) {
        for (const UploadChunk& c : lane->rings[frame_ % kFrames].list) g_perf.upload_bytes += c.used;
    }
    presents_++;
    frame_++;
    lent_.clear();
    HashAhead();
    frame_textures_.clear();
    Frame& next = CurrentFrame();
    WaitFence(next.fence);
    LandCpuReads();
    next.alloc->Reset();
    next.still_alloc->Reset();
    FreeGarbage(next);
    RecycleLanes();
    Recycle(next.texels);
    if (still_.Renew(presents_)) next.garbage.push_back(std::move(still_buffer_));
    if (texturedumper::Update()) ReleasePackTextures();
    L().cl->Reset(next.alloc.Get(), nullptr);
    Begin();
    if (presents_ % kKeptUnused == 0) ReleaseUnused();

    fps_frames_++;
    auto now = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(now - fps_start_).count();
    if (secs >= 0.5) {
        fps_ = fps_frames_ / secs;
        fps_frames_ = 0;
        fps_start_ = now;
    }
    if (diag::Perf()) LogPerf();
    if (t.height) guest_h_ = t.height;
    ApplySettings();
}


void D3D12Backend::UnbindDraw() {
    if (std::exchange(resolved_changed_, false)) {
        Unbind();
        return;
    }
    std::fill(std::begin(L().const_gpu), std::end(L().const_gpu), 0);
    L().binds = {};
}

// Passes

void D3D12Backend::Unbind() {
    Lane& lane = L();
    std::fill(std::begin(lane.const_gpu), std::end(lane.const_gpu), 0);
    lane.binds = {};
    lane.tables[0].clear();
    lane.tables[1].clear();
    if (OnRenderThread()) unbinds_++;
}

// kept by source; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsurePassPipeline(const PassInfo& p, DXGI_FORMAT rtv, uint32_t samples) {
    const uint32_t into[3] = {uint32_t(rtv), uint32_t(p.blend), samples};
    auto& pso = pass_pipelines_[Hash64(into, sizeof(into), PassSourceHash(p))];
    if (pso) return pso.Get();
    std::vector<uint8_t> vs;
    std::vector<uint8_t> ps;
    if (!CompileHlsl(PassSource(p.hlsl, p.vs), L"vs_6_0", vs)) return nullptr;
    if (!CompileHlsl(PassSource(p.hlsl, p.ps), L"ps_6_0", ps)) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.pRootSignature = root_.Get();
    d.VS = {vs.data(), vs.size()};
    d.PS = {ps.data(), ps.size()};
    D3D12_RENDER_TARGET_BLEND_DESC& b = d.BlendState.RenderTarget[0];
    b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    b.BlendEnable = p.blend != PassBlend::None;
    b.SrcBlend = kPassSrc[size_t(p.blend)];
    b.DestBlend = kPassDest[size_t(p.blend)];
    b.SrcBlendAlpha = D3D12_BLEND_ZERO;
    b.DestBlendAlpha = D3D12_BLEND_ONE;
    b.BlendOp = b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = rtv;
    d.SampleDesc.Count = samples;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso.Get();
}

// s0 linear, s1 point, both clamped
D3D12_GPU_DESCRIPTOR_HANDLE D3D12Backend::LinearSamplers() {
    D3D12_SAMPLER_DESC linear{};
    linear.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    linear.AddressU = linear.AddressV = linear.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    linear.MaxLOD = D3D12_FLOAT32_MAX;
    D3D12_SAMPLER_DESC point = linear;
    point.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    D3D12_SAMPLER_DESC pair[2] = {linear, point};
    return SamplerTable(SamplerRun(pair, 2));
}

// constants b1, views from t0, LinearSamplers
void D3D12Backend::FullScreen(ID3D12PipelineState* pso, uint32_t views, const void* constants, size_t bytes) {
    D3D12_GPU_DESCRIPTOR_HANDLE samplers = LinearSamplers();
    Alloc cb = Upload(kPassBytes, kCbAlign);
    if (bytes) std::memcpy(cb.cpu, constants, std::min(bytes, kPassBytes));
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootFlow, cb.gpu);
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsSamplers, samplers);
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    L().cl->DrawInstanced(3, 1, 0, 0);
    UnbindDraw();
}

// into the bound target of format rtv, over the bound viewport
void D3D12Backend::Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], DXGI_FORMAT rtv) {
    PassInfo p;
    p.hlsl = kBlitHlsl;
    p.ps = "blit";
    ID3D12PipelineState* pso = EnsurePassPipeline(p, rtv);
    if (!pso) return;
    Pic in;
    in.read = fmt;
    D3D12_SHADER_RESOURCE_VIEW_DESC v = PictureView(&in);
    uint32_t views = AllocViews(kPsTextures);
    dev_->CreateShaderResourceView(src, &v, ViewCpu(views));
    NullViews(views + 1, kPsTextures - 1);
    FullScreen(pso, views, uvrect, 4 * sizeof(float));
}

// into rtv, whose resource the caller made a render target
bool D3D12Backend::DrawPass(const PassInfo& p, D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h,
                            DXGI_FORMAT fmt, uint32_t samples) {
    constexpr uint32_t kInputs = uint32_t(std::size(PassInfo{}.in));
    ID3D12PipelineState* pso = EnsurePassPipeline(p, fmt, samples);
    if (!pso) return false;
    uint32_t views = AllocViews(kPsTextures);
    for (uint32_t i = 0; i < kInputs; i++) {
        const Pic* in = static_cast<const Pic*>(p.in[i]);
        if (in) Transition(in->res, *in->state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = PictureView(in);
        dev_->CreateShaderResourceView(in ? in->res : nullptr, &v, ViewCpu(views + i));
    }
    NullViews(views + kInputs, kPsTextures - kInputs);
    LinearSamplers();  // before the targets: a full sampler heap starts a new command list
    L().cl->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D12_RECT sc{0, 0, LONG(w), LONG(h)};
    if (p.rect[2]) sc = {p.rect[0], p.rect[1], p.rect[2], p.rect[3]};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    FullScreen(pso, views, p.constants, p.bytes);
    last_draw_ = {};
    return true;
}

// Render hooks

void D3D12Backend::HookCommand(const State& s, uint32_t id, const float* p, uint32_t n) {
    if (!hooks_) return;
    if (cap_) std::fprintf(cap_, "%04u hook command %u\n", cap_i_++, id);
    hooks_->Command(*this, s, id, p, n);
}

void D3D12Backend::ReleasePictures() {
    while (!pictures_.empty()) ReleasePicture(pictures_.back().get());
}

void D3D12Backend::ResetHooks() {
    ReleasePictures();
    hooks_->Reset(*this);
}

Picture* D3D12Backend::MakePicture(uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* pixels, uint32_t pitch) {
    if (free_rtv_.empty()) return nullptr;
    auto p = std::make_unique<Pic>();
    p->w = w;
    p->h = h;
    p->fmt = p->read = fmt;
    p->state = &p->own_state;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC d = TextureDesc(fmt, w, h);
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, p->own_state, nullptr,
                                             IID_PPV_ARGS(&p->own)))) {
        return nullptr;
    }
    p->res = p->own.Get();
    p->view = free_rtv_.back();
    free_rtv_.pop_back();
    dev_->CreateRenderTargetView(p->res, nullptr, Rtv(p->view));
    FillPicture(*p, pixels, pitch);
    pictures_.push_back(std::move(p));
    return pictures_.back().get();
}

// pixels, or black without any
void D3D12Backend::FillPicture(Pic& p, const void* pixels, uint32_t pitch) {
    if (!pixels) {
        Transition(p.res, *p.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float black[4] = {};
        L().cl->ClearRenderTargetView(Rtv(p.view), black, 0, nullptr);
        return;
    }
    const auto* from = static_cast<const uint8_t*>(pixels);
    UploadRows(p.res, 0, std::vector<uint8_t>(from, from + size_t(pitch) * p.h), pitch);
}

void D3D12Backend::ReleasePicture(Picture* p) {
    auto it = std::find_if(pictures_.begin(), pictures_.end(), [&](const auto& own) { return own.get() == p; });
    if (it == pictures_.end()) return;
    free_rtv_.push_back((*it)->view);
    Release(std::move((*it)->own));
    for (auto& copy : (*it)->texel) Release(std::move(copy));
    pictures_.erase(it);
}

Picture* D3D12Backend::Lend(TargetBase& base, bool stencil) {
    Target& t = static_cast<Target&>(base);
    ApplySpanClear(t);
    Pic& p = lent_.emplace_back();
    p.w = t.w;
    p.h = t.h;
    p.fmt = t.depth ? DXGI_FORMAT_R32_FLOAT : t.fmt;
    p.res = t.res.Get();
    p.state = &t.state;
    p.read = t.depth ? kDepthRead : t.fmt;
    if (stencil) p.read = kStencilRead;
    p.samples = t.samples;
    return &p;
}

Picture* D3D12Backend::FindResolve(uint32_t address, uint64_t key) {
    auto it = resolved_.find(ResolvedKey(address, key));
    if (it == resolved_.end() || !it->second.res || it->second.faces > 1) return nullptr;
    Resolved& r = it->second;
    r.used = presents_;
    // the view is of the level resolved last
    if (r.levels > 1) {
        D3D12_RENDER_TARGET_VIEW_DESC top{};
        top.Format = r.format;
        top.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
        dev_->CreateRenderTargetView(r.res.Get(), &top, Rtv(r.view));
    }
    Pic& p = lent_.emplace_back();
    p.w = uint32_t(std::ceil(r.width * r.scale));
    p.h = uint32_t(std::ceil(r.height * r.scale));
    p.fmt = p.read = r.format;
    p.res = r.res.Get();
    p.state = &r.state;
    p.view = r.view;
    return &p;
}

bool D3D12Backend::RunPass(const PassInfo& p, Picture& out) {
    Pic& to = static_cast<Pic&>(out);
    if (to.view == kNoView) return false;
    Transition(to.res, *to.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    return DrawPass(p, Rtv(to.view), to.w, to.h, to.fmt, 1);
}

bool D3D12Backend::RunPass(const PassInfo& p, TargetBase& out) {
    Target& t = static_cast<Target&>(out);
    if (t.depth) return false;
    ApplySpanClear(t);
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (!DrawPass(p, Rtv(t.view), t.w, t.h, t.fmt, t.samples)) return false;
    t.drawn = true;
    return true;
}

std::string D3D12Backend::PixelHlsl() {
    const Shader* ps = last_draw_.state ? last_draw_.state->ps : nullptr;
    if (!ps) return {};
    ShaderInfo info;
    return TranslateShader(ShaderStage::Pixel, ps->code.data(), ps->code.size(), *last_draw_.ps_opt, info);
}

bool D3D12Backend::Redraw(const std::string& pixel_hlsl, Picture& out) {
    Pic& to = static_cast<Pic&>(out);
    const LastDraw& d = last_draw_;
    if (!d.bound || to.view == kNoView || to.w != d.bound->w || to.h != d.bound->h) return false;
    // held: a build thread may outlive this renderer
    const Shader* owner = d.state->ps ? d.state->ps : d.state->vs;
    auto& ps = Host(owner).variants[Hash64(pixel_hlsl.data(), pixel_hlsl.size(), owner->hash)];
    if (!ps) {
        ps = std::make_unique<Variant>();
        Build(*ps, pixel_hlsl, barycentrics_ ? L"ps_6_1" : L"ps_6_0");
    }
    if (ps->building.load(std::memory_order_acquire)) Want(ps->wanted);
    if (ps->building.load(std::memory_order_acquire) || ps->dxil.empty()) return false;
    PipelineKey k = *d.key;
    k.ps = ps->key;
    std::fill(std::begin(k.rt_formats), std::end(k.rt_formats), 0);
    k.rt_formats[0] = to.fmt;
    k.ds_format = 0;
    k.samples = 1;
    std::fill(std::begin(k.blend), std::end(k.blend), kNoBlend);
    k.color_mask = 0xF;
    k.color_control = k.depth_control = 0;
    ID3D12PipelineState* pso = EnsurePipeline(k, *d.vs, ps.get(), {});
    if (!pso) return false;
    Transition(to.res, *to.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = Rtv(to.view);
    L().cl->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    L().cl->SetPipelineState(pso);
    L().cl->DrawIndexedInstanced(d.count, 1, 0, 0, 0);
    Unbind();
    return true;
}

bool D3D12Backend::ReadTexel(Picture& picture, uint32_t x, uint32_t y, void* texel) {
    Pic& p = static_cast<Pic&>(picture);
    if (!p.own || x >= p.w || y >= p.h) return false;
    ComPtr<ID3D12Resource>& buffer = p.texel[p.next];
    uint64_t& fence = p.fence[p.next];
    if (fence > fence_->GetCompletedValue()) return false;
    uint32_t bytes = PictureTexelBytes(p.fmt);
    bool got = false;
    if (fence) {
        D3D12_RANGE range{0, bytes};
        D3D12_RANGE none{0, 0};
        void* from = nullptr;
        got = SUCCEEDED(buffer->Map(0, &range, &from));
        if (got) std::memcpy(texel, from, bytes);
        if (got) buffer->Unmap(0, &none);
        fence = 0;
    }
    if (!buffer) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&buffer)))) {
            return got;
        }
    }
    D3D12_TEXTURE_COPY_LOCATION dst{buffer.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint.Footprint = {p.fmt, 1, 1, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};
    D3D12_TEXTURE_COPY_LOCATION src{p.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    D3D12_BOX box{x, y, 0, x + 1, y + 1, 1};
    Transition(p.res, *p.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
    fence = fence_value_ + 1;  // the next submission's
    p.next = (p.next + 1) % kFrames;
    return got;
}

// waits for the GPU
void D3D12Backend::SaveSwap(ID3D12Resource* bb, D3D12_RESOURCE_STATES& state) {
    D3D12_RESOURCE_DESC d = bb->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT64 total = 0;
    dev_->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &total);
    ComPtr<ID3D12Resource> readback;
    D3D12_HEAP_PROPERTIES rp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(total);
    if (FAILED(dev_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&readback))))
        return;
    D3D12_RESOURCE_STATES was = state;
    Transition(bb, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src{bb, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Transition(bb, state, was);
    Submit(true);
    uint8_t* p = nullptr;
    if (FAILED(readback->Map(0, nullptr, reinterpret_cast<void**>(&p)))) return;
    SaveScreenshot(uint32_t(d.Width), d.Height, p, fp.Footprint.RowPitch, d.Format == kOutFrameFormat);
    D3D12_RANGE none{0, 0};
    readback->Unmap(0, &none);
}


void D3D12Backend::StartCapture() {
    cap_dir_ = CaptureFolder(presents_);
    std::error_code ec;
    std::filesystem::create_directories(cap_dir_, ec);
    cap_ = _wfopen((cap_dir_ / "draws.txt").c_str(), L"w");
    cap_i_ = 0;
    cap_rt_ = nullptr;
    cap_ds_ = nullptr;
    cap_shaders_.clear();
    cap_counted_.clear();
    if (cap_) LOGR("capture: frame %llu into %ls", static_cast<unsigned long long>(presents_), cap_dir_.c_str());
}

void D3D12Backend::FinishCapture(const xenos::TextureFetch& front) {
    CapStep(nullptr);
    auto resolved = resolved_.find(ResolvedKey(front.base, 0));
    if (resolved != resolved_.end()) {
        Resolved& r = resolved->second;
        uint32_t w = uint32_t(std::ceil(r.width * r.scale));
        uint32_t h = uint32_t(std::ceil(r.height * r.scale));
        CapSave(r.res.Get(), r.state, r.format, 1, false, w, h, 1, "present");
    }
    CapCounts();
    std::fclose(cap_);
    cap_ = nullptr;
    LOGR("capture: %u steps saved", cap_i_);
}

// one more query for a draw's samples; made at the first capture
bool D3D12Backend::CapQuery() {
    if (cap_counted_.size() == kCapQueries) return false;
    if (cap_passed_) return true;
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kCapQueries, 0};
    D3D12_HEAP_PROPERTIES rp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(kCapQueries * sizeof(uint64_t));
    return SUCCEEDED(dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&cap_heap_))) &&
           SUCCEEDED(dev_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                   nullptr, IID_PPV_ARGS(&cap_passed_)));
}

void D3D12Backend::CapCounts() {
    if (cap_counted_.empty()) return;
    L().cl->ResolveQueryData(cap_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, 0, UINT(cap_counted_.size()),
                             cap_passed_.Get(), 0);
    Submit(true);
    uint64_t* passed = nullptr;
    if (FAILED(cap_passed_->Map(0, nullptr, reinterpret_cast<void**>(&passed)))) return;
    std::vector<std::pair<uint32_t, uint64_t>> draws;
    for (size_t i = 0; i < cap_counted_.size(); i++) draws.emplace_back(cap_counted_[i], passed[i]);
    cap_passed_->Unmap(0, nullptr);
    CapPassed(cap_, draws);
}

bool D3D12Backend::CapStep(Target* rt) {
    if (rt == cap_rt_) return false;
    Target* last = std::exchange(cap_rt_, rt);
    if (last) {
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_%u_%ux%u", cap_i_, last->surface.base, last->width, last->height);
        CapSave(*last, name, last->range);
        if (cap_ds_) {
            std::snprintf(name, sizeof(name), "%04u_depth_%u", cap_i_, cap_ds_->surface.base);
            CapSave(*cap_ds_, name, 1);
        }
    }
    return last != nullptr;
}

// float texels raw, which an 8-bit picture clips
void D3D12Backend::CapRaw(Resolved& r, const std::string& name) {
    static constexpr DXGI_FORMAT kFloats[] = {DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32G32_FLOAT,
                                              DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT};
    if (std::find(std::begin(kFloats), std::end(kFloats), r.format) == std::end(kFloats)) return;
    D3D12_RESOURCE_DESC d = r.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows = 0;
    UINT64 row_bytes = 0;
    UINT64 total = 0;
    dev_->GetCopyableFootprints(&d, 0, 1, 0, &fp, &rows, &row_bytes, &total);
    ComPtr<ID3D12Resource> readback;
    D3D12_HEAP_PROPERTIES rp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(total);
    if (FAILED(dev_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&readback))))
        return;
    Transition(r.res.Get(), r.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src{r.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Submit(true);
    uint8_t* p = nullptr;
    if (FAILED(readback->Map(0, nullptr, reinterpret_cast<void**>(&p)))) return;
    std::string file = name + "_" + std::to_string(d.Width) + "x" + std::to_string(rows) + "_" +
                       std::to_string(uint32_t(r.format)) + ".raw";
    std::ofstream out(cap_dir_ / file, std::ios::binary);
    for (UINT y = 0; y < rows; y++) out.write(reinterpret_cast<const char*>(p + y * fp.Footprint.RowPitch), row_bytes);
    CapNotFinite(cap_, r.format, p, fp.Footprint.RowPitch, size_t(row_bytes), rows);
    readback->Unmap(0, nullptr);
}

void D3D12Backend::CapSave(Target& t, const std::string& name, float mul) {
    DXGI_FORMAT view = t.depth ? kDepthRead : ReadFormat(t);
    CapSave(t.res.Get(), t.state, view, t.samples, t.depth, t.w, t.h, t.depth ? 1 : mul, name);
}

void D3D12Backend::Capture(TargetBase& base, const char* tag) {
    if (!cap_) return;
    Target& t = static_cast<Target&>(base);
    last_draw_ = {};
    char name[48];
    std::snprintf(name, sizeof(name), "%04u_%s_%u", cap_i_++, tag, t.surface.base);
    CapSave(t, name, t.range);
}

void D3D12Backend::CapState(const State& s) {
    std::fprintf(cap_, "     colour %08X %08X %08X %08X mask %08X surface %08X depth %08X %08X blend %08X stencil %08X\n",
                 ColorInfo(s, 0), ColorInfo(s, 1), ColorInfo(s, 2), ColorInfo(s, 3), s.Reg(kRbColorMask),
                 s.Reg(kRbSurfaceInfo), s.Reg(kRbDepthInfo), s.Reg(kRbDepthControl), s.Reg(kRbBlendControl0),
                 s.Reg(kRbStencilRefMask));
    uint32_t tl = s.Reg(kPaScWindowScissorTl);
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    uint32_t wo = s.Reg(kPaScWindowOffset);
    std::fprintf(cap_, "     scissor %u %u %u %u%s offset %d %d viewport %g %g %g %g z %g %g vte %08X tiled %u\n",
                 Bits(tl, 0, 15), Bits(tl, 16, 15), Bits(br, 0, 15), Bits(br, 16, 15),
                 Bits(tl, 31, 1) ? " no offset" : "", SignedBits(wo, 0, 15), SignedBits(wo, 16, 15),
                 s.RegF(kPaClVportXScale), s.RegF(kPaClVportXScale + 1), s.RegF(kPaClVportXScale + 2),
                 s.RegF(kPaClVportXScale + 3), s.RegF(kPaClVportXScale + 4), s.RegF(kPaClVportXScale + 5),
                 s.Reg(kPaClVteCntl), s.tiled_height);
    std::fprintf(cap_, "     colour control %08X alpha ref %g mode %08X clip %08X\n", s.Reg(kRbColorControl),
                 s.RegF(kRbAlphaRef), s.Reg(kPaSuScModeCntl), s.Reg(kPaClClipCntl));
}

void D3D12Backend::CapFetch(const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::fprintf(cap_, "       fetch %08X %08X %08X %08X %08X %08X\n", fetch[0], fetch[1], fetch[2], fetch[3], fetch[4],
                 fetch[5]);
    constexpr uint32_t kSmallTexels = 256;
    constexpr size_t kShownBytes = 16;
    if (!t.base || t.width * t.height > kSmallTexels) return;
    std::vector<uint8_t> rows;
    uint32_t pitch = 0;
    xenos::LoadLevel(Guest(0), t, xenos::Levels(t)[0], 0, rows, pitch);
    std::fprintf(cap_, "       texels");
    for (size_t i = 0; i < std::min(rows.size(), kShownBytes); i++) std::fprintf(cap_, " %02X", rows[i]);
    std::fputc('\n', cap_);
}

void D3D12Backend::CapConstants(const char* stage, const uint8_t* be, const ShaderInfo& info) {
    bool relative = info.constants[0] == ~0ull && info.constants[1] == ~0ull;
    if (relative) std::fprintf(cap_, "     %s constants read relative\n", stage);
    for (uint32_t i = 0; i < 256; i++) {
        if (!relative && !(info.constants[i / 128] >> (i / 2 % 64) & 1)) continue;
        float v[4];
        for (uint32_t k = 0; k < 4; k++) {
            uint32_t bits = Be32(be + i * 16 + k * 4);
            std::memcpy(&v[k], &bits, 4);
        }
        std::fprintf(cap_, "     %s c%u %g %g %g %g\n", stage, i, v[0], v[1], v[2], v[3]);
    }
}

void D3D12Backend::CapStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max) {
    constexpr uint32_t kShownBytes = 16;
    std::fprintf(cap_, "     vertices %u to %u base %d\n", min, max, a.base_vertex);
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        const VertexFetchConstant& f = sf.fetch;
        std::fprintf(cap_, "     vfetch %zu offset %u stride %u format %X swizzle %03X endian %u size %u", k, f.address,
                     f.stride, f.format, f.swizzle, sf.endian, sf.size);
        int64_t at = (int64_t(min) + a.base_vertex) * f.stride + f.address;
        if (sf.data && at >= sf.first && at + kShownBytes <= sf.size) {
            const uint8_t* p = sf.data + (at - sf.first);
            std::fprintf(cap_, " bytes");
            for (uint32_t i = 0; i < kShownBytes; i++) std::fprintf(cap_, " %02X", p[i]);
        }
        std::fputc('\n', cap_);
    }
}

void D3D12Backend::CapShader(const Shader* sh, const ShaderOptions& opt, uint64_t key) {
    if (!cap_shaders_.insert(key).second) return;
    ShaderInfo info;
    std::string hlsl = TranslateShader(sh->stage, sh->code.data(), sh->code.size(), opt, info);
    std::filesystem::path dir = cap_dir_ / "shaders";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx.hlsl", static_cast<unsigned long long>(key));
    std::ofstream(dir / name, std::ios::binary) << hlsl;
}

// 8-bit copy as BMP; waits for the GPU
void D3D12Backend::CapSave(ID3D12Resource* res, D3D12_RESOURCE_STATES& state, DXGI_FORMAT view, uint32_t samples,
                           bool depth, uint32_t w, uint32_t h, float mul, const std::string& name) {
    constexpr DXGI_FORMAT kBgra = DXGI_FORMAT_B8G8R8A8_UNORM;
    ID3D12PipelineState* pso = EnsureResolvePipeline(kBgra, samples > 1);
    if (!pso || !w || !h || free_rtv_.empty()) return;
    ComPtr<ID3D12Resource> copy;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC d = TextureDesc(kBgra, w, h);
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_RESOURCE_STATES copy_state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, copy_state, nullptr, IID_PPV_ARGS(&copy))))
        return;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT64 total = 0;
    dev_->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &total);
    ComPtr<ID3D12Resource> readback;
    D3D12_HEAP_PROPERTIES rp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(total);
    if (FAILED(dev_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&readback))))
        return;
    uint32_t rtv = free_rtv_.back();
    dev_->CreateRenderTargetView(copy.Get(), nullptr, Rtv(rtv));
    uint32_t views = AllocViews(kPsTextures);
    NullViews(views + 1, kPsTextures - 1);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = view;
    v.ViewDimension = samples > 1 ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    v.Texture2D.MipLevels = 1;
    Transition(res, state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    dev_->CreateShaderResourceView(res, &v, ViewCpu(views));
    float cb[12] = {0, 0, float(w), float(h), float(samples), !depth ? 0.0f : g_title_depth ? -1.0f : 1.0f, mul};
    D3D12_GPU_VIRTUAL_ADDRESS addr = UploadConstants(cb, sizeof(cb));
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Rtv(rtv);
    L().cl->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D12_RECT sc{0, 0, LONG(w), LONG(h)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootVsConsts, addr);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, addr);
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);
    Transition(copy.Get(), copy_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src{copy.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Submit(true);
    uint8_t* p = nullptr;
    if (FAILED(readback->Map(0, nullptr, reinterpret_cast<void**>(&p)))) return;
    std::vector<uint8_t> px(size_t(w) * h * 4);
    for (uint32_t y = 0; y < h; y++) std::memcpy(&px[size_t(y) * w * 4], p + size_t(y) * fp.Footprint.RowPitch, w * 4);
    readback->Unmap(0, nullptr);
    WriteBmp(cap_dir_ / (name + ".bmp"), w, h, px);
}


void D3D12Backend::BeginQuery(uint32_t q) {
    q %= kQueryCount;
    if (!queries_[q].open) open_queries_++;
    if (queries_[q].running) StopQuery(q);
    queries_[q] = {0, true};
}

// from the title's draw on: the renderer's own passes would count
void D3D12Backend::RunQueries(const Target& tested) {
    for (uint32_t q = 0; q < kQueryCount; q++) {
        if (!queries_[q].open) continue;
        queries_[q].per_title = tested.SamplesPerTitle();
        if (std::exchange(queries_[q].running, true)) continue;
        L().cl->BeginQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, q);
    }
}

void D3D12Backend::EndQuery(uint32_t q) {
    q %= kQueryCount;
    if (!queries_[q].open) return;
    if (!queries_[q].running) L().cl->BeginQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, q);  // counts none
    queries_[q].open = queries_[q].running = false;
    open_queries_--;
    StopQuery(q);
    // resolved in the next submission
    queries_[q].fence = fence_value_ + 1;
}

void D3D12Backend::StopQuery(uint32_t q) {
    L().cl->EndQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, q);
    L().cl->ResolveQueryData(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, q, 1, query_read_.Get(), q * 8ull);
}

bool D3D12Backend::ReadQuery(uint32_t q, uint64_t& count) {
    D3D12_RANGE range{q * 8ull, q * 8ull + 8};
    uint64_t* p = nullptr;
    if (FAILED(query_read_->Map(0, &range, reinterpret_cast<void**>(&p)))) {
        lost_ = FAILED(dev_->GetDeviceRemovedReason());
        return false;
    }
    count = p[q];
    D3D12_RANGE none{0, 0};
    query_read_->Unmap(0, &none);
    return true;
}

// a query left open in a list loses the GPU: count in parts
void D3D12Backend::PauseQueries() {
    for (uint32_t q = 0; open_queries_ && q < kQueryCount; q++) {
        if (queries_[q].running) StopQuery(q);
    }
}

void D3D12Backend::ResumeQueries() {
    for (uint32_t q = 0; open_queries_ && q < kQueryCount; q++) {
        if (!queries_[q].running) continue;
        uint64_t part = 0;
        if (ReadQuery(q, part)) queries_[q].counted += part;
        queries_[q].running = false;
    }
}

bool D3D12Backend::QueryResult(uint32_t q, uint32_t& samples) {
    q %= kQueryCount;
    const Query& query = queries_[q];
    if (query.open || !query.fence) return false;
    if (query.fence > fence_value_) Kick();
    if (fence_->GetCompletedValue() < query.fence) return false;
    uint64_t count = 0;
    if (!ReadQuery(q, count)) return false;
    samples = TitleSamples(query.counted + count, query.per_title);
    return true;
}

}  // namespace

std::unique_ptr<Backend> CreateBackend() { return std::make_unique<D3D12Backend>(); }

}  // namespace gpu
