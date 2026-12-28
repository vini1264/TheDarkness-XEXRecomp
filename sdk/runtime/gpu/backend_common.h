#pragma once
// Shared by all renderers
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3dcommon.h>
#include <dxgiformat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "gpu/shaders.h"
#include "gpu/state.h"
#include "gpu/xenos_format.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace gpu {

inline uint32_t Bits(uint32_t v, uint32_t at, uint32_t n) { return v >> at & ((1u << n) - 1); }
inline int32_t SignedBits(uint32_t v, uint32_t at, uint32_t n) {
    return int32_t(Bits(v, at, n) << (32 - n)) >> (32 - n);
}

inline uint32_t Be32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

// GPU addresses are physical, read through the 4 KB window
inline const uint8_t* Guest(uint32_t address) { return mem::Base() + mem::VirtualFromPhysical(address); }

// held in the closest host format with at least their range
inline DXGI_FORMAT ColorFormat(uint32_t f) {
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

inline DXGI_FORMAT ColorResourceFormat(uint32_t f) { return f <= 1 ? DXGI_FORMAT_R8G8B8A8_TYPELESS : ColorFormat(f); }

inline DXGI_FORMAT ColorReadFormat(uint32_t f) { return f <= 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : ColorFormat(f); }

inline bool WideColor(uint32_t f) { return f == 5 || f == 7 || f == 15; }

inline uint64_t ResolvedKey(uint32_t base, uint64_t key) { return uint64_t(base) | key << 32; }

inline uint32_t SurfacePitch(const State& s) { return Bits(s.Reg(kRbSurfaceInfo), 0, 14); }

inline uint32_t SurfaceSamples(const State& s) {
    return 1u << std::min<uint32_t>(Bits(s.Reg(kRbSurfaceInfo), 16, 2), 2);
}

inline uint32_t TargetWidth(const State& s) { return std::max(SurfacePitch(s), s.tiled_width); }

inline uint32_t ColorInfo(const State& s, uint32_t i) { return s.Reg(i == 0 ? kRbColorInfo : kRbColor1Info + i - 1); }

// _AS_ formats share EDRAM bytes with their base format
inline uint32_t EdramColorFormat(uint32_t f) {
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
inline bool RawResolve(const State& s, const ResolveArgs& r, bool depth, uint32_t held_format) {
    if (depth || held_format != kColor2_10_10_10Float) return false;
    return EdramColorFormat(Bits(ColorInfo(s, r.source), 16, 4)) == kColor2_10_10_10;
}

// only bits the pipeline reads, so pipelines aren't made per value
inline uint32_t PipelineDepthControl(uint32_t c) {
    uint32_t used = 0;
    if (Bits(c, 1, 1)) used |= 0x76;
    if (Bits(c, 0, 1)) used |= Bits(c, 7, 1) ? 0xFFFFFF81 : 0x000FFF01;
    return c & used;
}

inline void ReadFetch(const State& s, uint32_t index, uint32_t out[6]) {
    for (uint32_t k = 0; k < 6; k++) out[k] = Be32(s.fetch + (index * 6 + k) * 4);
}

inline bool FlatFetch(const TextureBinding& b, const xenos::TextureFetch& t) {
    return b.dimension == uint8_t(xenos::Dimension::D3) && t.dimension == xenos::Dimension::D2;
}

inline bool DeepFetch(const TextureBinding& b, const xenos::TextureFetch& t) {
    return b.dimension == uint8_t(xenos::Dimension::D2) && t.dimension == xenos::Dimension::D3;
}

// the instruction's filters override the fetch constant's
inline bool PointFiltered(const TextureBinding& b, const xenos::TextureFetch& t) {
    uint32_t mag = b.mag != kFilterFromFetch ? b.mag : t.mag_filter;
    uint32_t min = b.min != kFilterFromFetch ? b.min : t.min_filter;
    return !(mag & 1) && !(min & 1);
}

// resolved textures and their shift (resolved_ps)
struct ResolveShift {
    uint32_t slots = 0;
    uint32_t point = 0;  // of slots, those point filtered (DrawConstants::point_ps)
    uint32_t depth = 0;  // of point, depth textures (DrawConstants::depth_ps)
    uint32_t copies = 0;  // colour resolves, held ones too (DrawConstants::copies_ps)
    float shift = 0;
};

// below scale 1 the shift is negative, for whole texels at 1:1
inline void AddResolve(ResolveShift& r, uint32_t slot, float scale, bool point, bool depth = false) {
    r.slots |= 1u << slot;
    if (point) r.point |= 1u << slot;
    if (point && depth) r.depth |= 1u << slot;
    r.shift = (scale - 1) / 2;
}
inline void AddResolves(ResolveShift& r, const ResolveShift& slot) {
    r.copies |= slot.copies;
    if (!slot.slots) return;
    r.slots |= slot.slots;
    r.point |= slot.point;
    r.depth |= slot.depth;
    r.shift = slot.shift;
}

inline uint32_t PhysicalOf(uint32_t address) { return address & (mem::kPhysicalSize - 1); }

// target height comes from the scissor
inline uint32_t TargetHeight(const State& s) {
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    return std::max<uint32_t>({Bits(br, 16, 15), s.tiled_height, 1});
}

inline uint64_t TargetMapKey(uint32_t base, uint32_t format, uint32_t samples, bool depth, uint32_t width,
                             uint64_t key) {
    uint64_t k = uint64_t(base) | uint64_t(format) << 12 | uint64_t(depth) << 16 | uint64_t(samples) << 17 |
                 uint64_t(width) << 24;
    return k ^ key * 0x9E3779B97F4A7C15ull;
}

// host pixel i is title i / scale, so tiles meet
inline RECT HostRect(const Rect& r, float scale) {
    auto edge = [scale](int32_t v) { return LONG(std::ceil(v * scale)); };
    return {edge(r.x1), edge(r.y1), edge(r.x2), edge(r.y2)};
}

struct IndexRange {
    uint32_t min;
    uint32_t max;
};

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

// stable checks before watching pages, well past a 15 fps video
constexpr uint32_t kWatchAfter = 240;

template <class T>
uint64_t GuestBytes(const T& tex) {
    uint64_t bytes = 0;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t, uint32_t size) { bytes += size; });
    return bytes;
}

template <class T>
uint64_t PageWrites(const T& tex) {
    uint64_t sum = 0;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t address, uint32_t size) {
        sum += mem::WriteSum(PhysicalOf(address), size);
    });
    return sum;
}

template <class T>
bool Unwritten(T& tex) {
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

template <class T>
bool WatchPages(T& tex) {
    tex.writes_seen = mem::Writes();
    tex.write_sum = PageWrites(tex);
    bool ok = true;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t address, uint32_t size) {
        ok = ok && mem::Watch(PhysicalOf(address), size);
    });
    tex.watched = ok;
    return ok;
}

constexpr uint32_t kBmpHeaderBytes = 54;
constexpr uint32_t kBmpInfoBytes = 40;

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
            {
                std::lock_guard lock(lock_);
                if (--busy_ == 0) done_.notify_one();
            }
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

void WriteBmp(const std::filesystem::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& bgra);
uint64_t SpanHash(const void* data, size_t n, uint64_t seed);
uint64_t GuestHash(const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels);
DXGI_FORMAT HostTextureFormat(const xenos::TextureFetch& t);
// flat, deep and gamma masks of the stage's fetches
void FlatFetches(const State& s, const ShaderInfo& info, bool flat[32], bool deep[32], uint8_t gamma[32]);
void FillFetchLayouts(const DrawArgs& a, const ShaderInfo& vs, FetchLayouts& out);
void ExpAdjusts(const State& s, const ShaderInfo& info, int8_t adjust[32], uint8_t mask[32]);

struct GammaRamp {
    float entries[256 * 4];
    GammaRamp() {
        for (uint32_t i = 0; i < 256; i++) entries[i * 4] = entries[i * 4 + 1] = entries[i * 4 + 2] = float(i) / 255;
    }
    void Set(const uint16_t* ramp) {
        for (uint32_t c = 0; c < 3; c++)
            for (uint32_t i = 0; i < 256; i++) entries[i * 4 + c] = float(ramp[c * 256 + i]) / 65535;
    }
};
Rect GuestScissor(const State& s, uint32_t w, uint32_t h);
// host format and the resolve pass's ints
bool IntegerResolve(const ResolveArgs& r, DXGI_FORMAT& held, float ints[4]);
void FillDrawConstants(const State& s, uint32_t width, uint32_t height, float scale, DrawConstants& c);
// a point list drawn as quads: its size and limits
void FillPointConstants(const State& s, DrawConstants& c);
bool DirectTopology(uint32_t prim, D3D_PRIMITIVE_TOPOLOGY& topo);
IndexRange CopyIndices16(const uint8_t* in, uint32_t count, bool swap, uint32_t* out);
IndexRange CopyIndices32(const uint8_t* in, uint32_t count, xenos::Endian e, uint32_t* out);
// to guest memory; with a pool, bands in parallel
void WriteTexels(const uint8_t* p, uint32_t row_pitch, float scale, const xenos::TextureFetch& t);
void WriteTexels(WorkPool& pool, const uint8_t* p, uint32_t row_pitch, float scale, const xenos::TextureFetch& t);

void CapState(FILE* out, const State& s);
void CapFetch(FILE* out, const uint32_t fetch[6], const xenos::TextureFetch& t);
void CapConstants(FILE* out, const char* stage, const uint8_t* be, const ShaderInfo& info);
void CapStreams(FILE* out, const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
// F3: raw indices and vertices under buffers
void CapBuffers(FILE* out, const std::filesystem::path& dir, uint32_t step, const DrawArgs& a, const ShaderInfo& vs,
                uint32_t min, uint32_t max);

}  // namespace gpu
