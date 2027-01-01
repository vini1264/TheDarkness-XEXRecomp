#include "gpu/backend_common.h"

#include <dxgi1_6.h>
#include <wrl/client.h>

#include <bit>
#include <cmath>
#include <cwchar>
#include <fstream>

#include "gpu/backend.h"
#include "gpu/compiler.h"
#include "gpu/target.h"
#include "core/log.h"

namespace gpu {

namespace {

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

constexpr float kSdrWhiteUnit = 0.08f;  // Windows' SDR white level: 1000 is 80 nits
constexpr float kMaxPeakNits = 4000.0f;  // brighter is a display without calibration reporting PQ's 10000

std::atomic<bool> g_hdr_on{false};

bool FindOutput(IDXGIFactory1* factory, HMONITOR mon, DXGI_OUTPUT_DESC1& desc) {
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT a = 0; factory->EnumAdapters1(a, &adapter) != DXGI_ERROR_NOT_FOUND; a++) {
        Microsoft::WRL::ComPtr<IDXGIOutput> output;
        for (UINT o = 0; adapter->EnumOutputs(o, &output) != DXGI_ERROR_NOT_FOUND; o++) {
            Microsoft::WRL::ComPtr<IDXGIOutput6> output6;
            if (FAILED(output.As(&output6)) || FAILED(output6->GetDesc1(&desc))) continue;
            if (desc.Monitor == mon) return true;
        }
    }
    return false;
}

// Windows' SDR content brightness of the monitor
float SdrWhiteNits(HMONITOR mon, float fallback) {
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    UINT32 path_count = 0;
    UINT32 mode_count = 0;
    if (!GetMonitorInfoW(mon, &info)) return fallback;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &path_count, &mode_count) != ERROR_SUCCESS) return fallback;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(path_count);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(mode_count);
    LONG queried = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &path_count, paths.data(), &mode_count, modes.data(),
                                      nullptr);
    if (queried != ERROR_SUCCESS) return fallback;
    for (UINT32 i = 0; i < path_count; i++) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        source.header.size = sizeof(source);
        source.header.adapterId = paths[i].sourceInfo.adapterId;
        source.header.id = paths[i].sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS) continue;
        if (std::wcscmp(source.viewGdiDeviceName, info.szDevice) != 0) continue;
        DISPLAYCONFIG_SDR_WHITE_LEVEL white{};
        white.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
        white.header.size = sizeof(white);
        white.header.adapterId = paths[i].targetInfo.adapterId;
        white.header.id = paths[i].targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&white.header) != ERROR_SUCCESS) break;
        return float(white.SDRWhiteLevel) * kSdrWhiteUnit;
    }
    return fallback;
}

}  // namespace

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

uint64_t GuestHash(const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels) {
    uint64_t h = 0;
    EachSpan(t, levels, [&](uint32_t address, uint32_t size) { h = SpanHash(Guest(address), size, h); });
    return h;
}

DXGI_FORMAT HostTextureFormat(const xenos::TextureFetch& t) {
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool is_signed = std::any_of(std::begin(t.sign), std::end(t.sign), [](xenos::Sign s) {
        return s == xenos::Sign::Signed;
    });
    return is_signed && fi.host_signed != DXGI_FORMAT_UNKNOWN ? fi.host_signed : fi.host;
}

Edram ColorSurface(const State& s, uint32_t i) {
    uint32_t info = ColorInfo(s, i);
    return {Bits(info, 0, 12), EdramColorFormat(Bits(info, 16, 4)), SurfaceSamples(s), SurfacePitch(s)};
}

Edram DepthSurface(const State& s) {
    uint32_t info = s.Reg(kRbDepthInfo);
    return {Bits(info, 0, 12), Bits(info, 16, 1), SurfaceSamples(s), SurfacePitch(s)};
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

void FillFetchLayouts(const DrawArgs& a, const ShaderInfo& vs, FetchLayouts& out) {
    out.clear();
    if (!a.streams) return;
    // the last fetch is the host's when tessellated
    size_t count = vs.fetches.size() - (vs.control_points ? 1 : 0);
    for (size_t k = 0; k < count; k++) {
        const StreamFetch& sf = a.streams[k];
        out.push_back({sf.fetch.format | sf.endian << 8, sf.fetch.swizzle});
    }
}

bool DirectTopology(uint32_t prim, D3D_PRIMITIVE_TOPOLOGY& topo) {
    switch (prim) {
        case kPrimLineList: topo = D3D_PRIMITIVE_TOPOLOGY_LINELIST; return true;
        case kPrimLineStrip: topo = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP; return true;
        case kPrimTriangleList: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST; return true;
        case kPrimTriangleStrip: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP; return true;
        default: return false;
    }
}

Rect GuestScissor(const State& s, uint32_t w, uint32_t h) {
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

namespace {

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

}  // namespace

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

void FillDrawConstants(const State& s, uint32_t width, uint32_t height, float scale, DrawConstants& c) {
    // title pixels; the viewport ends on a whole host pixel
    float w = std::ceil(width * scale) / scale;
    float h = std::ceil(height * scale) / scale;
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
        float half = centred ? 0.5f : 0.5f / scale;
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
    c.vpos_scale = 1 / scale;
    c.centre_shift = whole_centres ? (scale - 1) / 2 : 0;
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

// radii in 12.4, height low and width high
void FillPointConstants(const State& s, DrawConstants& c) {
    uint32_t size = s.Reg(kPaSuPointSize);
    uint32_t limit = s.Reg(kPaSuPointMinmax);
    c.points = 1;
    c.point_size[0] = Bits(size, 16, 16) / 8.0f;
    c.point_size[1] = Bits(size, 0, 16) / 8.0f;
    c.point_limit[0] = Bits(limit, 0, 16) / 8.0f;
    c.point_limit[1] = Bits(limit, 16, 16) / 8.0f;
}

// 16-bit indices widened, strip cuts kept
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

namespace {

// a 32 bit texel's bytes in the order SwapEndian puts them
uint32_t SwapTexel32(uint32_t v, xenos::Endian e) {
    switch (e) {
        case xenos::Endian::Swap8In16: return (v >> 8 & 0x00FF00FF) | (v << 8 & 0xFF00FF00);
        case xenos::Endian::Swap8In32: return __builtin_bswap32(v);
        case xenos::Endian::Swap16In32: return v >> 16 | v << 16;
        default: return v;
    }
}

// where WriteTexels puts a level's texels in guest memory
struct TexelLayout {
    uint8_t* memory;
    uint32_t pitch;  // in texels
    uint32_t log2;   // of the bytes per texel
    bool tiled;
    bool depth;  // the host holds 20e4 depth as 32 bit floats
    xenos::Endian endian;
};

// columns[x]: byte offset of title texel x
void WriteTexelRow(const TexelLayout& out, const uint8_t* row, const std::vector<size_t>& columns, uint32_t y) {
    uint32_t bytes = 1u << out.log2;
    for (uint32_t x = 0; x < columns.size(); x++) {
        uint32_t index = out.tiled ? xenos::TiledOffset2D(x, y, out.pitch, out.log2) : y * out.pitch + x;
        uint8_t* to = out.memory + (size_t(index) << out.log2);
        const uint8_t* from = row + columns[x];
        if (bytes == 4) {
            uint32_t v;
            std::memcpy(&v, from, 4);
            if (out.depth) v = xenos::Depth24FloatBits(std::bit_cast<float>(v)) << 8;
            v = SwapTexel32(v, out.endian);
            std::memcpy(to, &v, 4);
            continue;
        }
        uint8_t texel[16];
        std::memcpy(texel, from, bytes);
        xenos::SwapEndian(texel, bytes, out.endian);
        std::memcpy(to, texel, bytes);
    }
}

// a host copy on its way to guest memory
struct TexelCopy {
    const uint8_t* p;
    uint32_t row_pitch;
    float scale;  // host texels per title texel
    uint32_t height;
    TexelLayout out;
    std::vector<size_t> columns;  // byte offset of each title texel in a host row
};

TexelCopy MakeTexelCopy(const uint8_t* p, uint32_t row_pitch, float scale, const xenos::TextureFetch& t) {
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    xenos::Level l = xenos::Levels(t)[0];
    TexelCopy c{p, row_pitch, scale, std::min(t.height, l.rows_blocks), {}, {}};
    c.out = {const_cast<uint8_t*>(Guest(l.address)), l.pitch_blocks, uint32_t(std::countr_zero(fi.bytes)), t.tiled,
             fi.convert == xenos::Convert::kDepth24Float, t.endian};
    c.columns.resize(std::min(t.width, l.pitch_blocks));
    for (uint32_t x = 0; x < c.columns.size(); x++) c.columns[x] = size_t((x + 0.5f) * scale) * fi.bytes;
    return c;
}

// each title texel the host texel at its centre
void WriteTexelRows(const TexelCopy& c, uint32_t first, uint32_t end) {
    for (uint32_t y = first; y < end; y++) {
        WriteTexelRow(c.out, c.p + size_t((y + 0.5f) * c.scale) * c.row_pitch, c.columns, y);
    }
}

}  // namespace

void WriteTexels(const uint8_t* p, uint32_t row_pitch, float scale, const xenos::TextureFetch& t) {
    TexelCopy c = MakeTexelCopy(p, row_pitch, scale, t);
    WriteTexelRows(c, 0, c.height);
}

void WriteTexels(WorkPool& pool, const uint8_t* p, uint32_t row_pitch, float scale, const xenos::TextureFetch& t) {
    constexpr uint32_t kBandRows = 32;
    TexelCopy c = MakeTexelCopy(p, row_pitch, scale, t);
    // bands write different texels
    pool.Run((c.height + kBandRows - 1) / kBandRows, [&](size_t band) {
        uint32_t first = uint32_t(band) * kBandRows;
        WriteTexelRows(c, first, std::min(c.height, first + kBandRows));
    });
}

void CapState(FILE* out, const State& s) {
    std::fprintf(out, "     colour %08X %08X %08X %08X mask %08X surface %08X depth %08X %08X blend %08X stencil %08X\n",
                 ColorInfo(s, 0), ColorInfo(s, 1), ColorInfo(s, 2), ColorInfo(s, 3), s.Reg(kRbColorMask),
                 s.Reg(kRbSurfaceInfo), s.Reg(kRbDepthInfo), s.Reg(kRbDepthControl), s.Reg(kRbBlendControl0),
                 s.Reg(kRbStencilRefMask));
    uint32_t tl = s.Reg(kPaScWindowScissorTl);
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    uint32_t wo = s.Reg(kPaScWindowOffset);
    std::fprintf(out, "     scissor %u %u %u %u%s offset %d %d viewport %g %g %g %g vte %08X tiled %u\n",
                 Bits(tl, 0, 15), Bits(tl, 16, 15), Bits(br, 0, 15), Bits(br, 16, 15),
                 Bits(tl, 31, 1) ? " no offset" : "", SignedBits(wo, 0, 15), SignedBits(wo, 16, 15),
                 s.RegF(kPaClVportXScale), s.RegF(kPaClVportXScale + 1), s.RegF(kPaClVportXScale + 2),
                 s.RegF(kPaClVportXScale + 3), s.Reg(kPaClVteCntl), s.tiled_height);
    std::fprintf(out, "     colour control %08X alpha ref %g mode %08X clip %08X\n", s.Reg(kRbColorControl),
                 s.RegF(kRbAlphaRef), s.Reg(kPaSuScModeCntl), s.Reg(kPaClClipCntl));
}

void CapFetch(FILE* out, const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::fprintf(out, "       fetch %08X %08X %08X %08X %08X %08X\n", fetch[0], fetch[1], fetch[2], fetch[3], fetch[4],
                 fetch[5]);
    constexpr uint32_t kSmallTexels = 256;
    constexpr size_t kShownBytes = 16;
    if (!t.base || t.width * t.height > kSmallTexels) return;
    std::vector<uint8_t> rows;
    uint32_t pitch = 0;
    xenos::LoadLevel(Guest(0), t, xenos::Levels(t)[0], 0, rows, pitch);
    std::fprintf(out, "       texels");
    for (size_t i = 0; i < std::min(rows.size(), kShownBytes); i++) std::fprintf(out, " %02X", rows[i]);
    std::fputc('\n', out);
}

void CapConstants(FILE* out, const char* stage, const uint8_t* be, const ShaderInfo& info) {
    bool relative = info.constants[0] == ~0ull && info.constants[1] == ~0ull;
    if (relative) std::fprintf(out, "     %s constants read relative\n", stage);
    for (uint32_t i = 0; i < 256; i++) {
        if (!relative && !(info.constants[i / 128] >> (i / 2 % 64) & 1)) continue;
        float v[4];
        for (uint32_t k = 0; k < 4; k++) {
            uint32_t bits = Be32(be + i * 16 + k * 4);
            std::memcpy(&v[k], &bits, 4);
        }
        std::fprintf(out, "     %s c%u %g %g %g %g\n", stage, i, v[0], v[1], v[2], v[3]);
    }
}

void CapStreams(FILE* out, const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max) {
    constexpr uint32_t kShownBytes = 16;
    std::fprintf(out, "     vertices %u to %u base %d\n", min, max, a.base_vertex);
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        const VertexFetchConstant& f = sf.fetch;
        std::fprintf(out, "     vfetch %zu offset %u stride %u format %X swizzle %03X endian %u size %u", k, f.address,
                     f.stride, f.format, f.swizzle, sf.endian, sf.size);
        int64_t at = (int64_t(min) + a.base_vertex) * f.stride + f.address;
        if (sf.data && at >= sf.first && at + kShownBytes <= sf.size) {
            const uint8_t* p = sf.data + (at - sf.first);
            std::fprintf(out, " bytes");
            for (uint32_t i = 0; i < kShownBytes; i++) std::fprintf(out, " %02X", p[i]);
        }
        std::fputc('\n', out);
    }
}

void CapBuffers(FILE* out, const std::filesystem::path& dir, uint32_t step, const DrawArgs& a, const ShaderInfo& vs,
                uint32_t min, uint32_t max) {
    std::error_code ec;
    std::filesystem::create_directories(dir / "buffers", ec);
    auto save = [&](const char* kind, size_t k, const uint8_t* p, uint64_t size) {
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_%s_%zu.bin", step, kind, k);
        std::ofstream file(dir / "buffers" / name, std::ios::binary);
        file.write(reinterpret_cast<const char*>(p), std::streamsize(size));
        return std::string(name);
    };
    if (a.indices) {
        std::string name = save("indices", 0, a.indices, uint64_t(a.count) * (a.index32 ? 4 : 2));
        std::fprintf(out, "     indices %u bit endian %u in %s\n", a.index32 ? 32 : 16, a.index_endian, name.c_str());
    }
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        if (!sf.data) continue;
        // fetches of one stream share the file of the first
        size_t owner = 0;
        while (a.streams[owner].data != sf.data) owner++;
        // the bytes the host uploads for the draw
        uint32_t stride = std::max(a.streams[owner].fetch.stride, 4u);
        int64_t low = vs.fetch_anywhere ? 0 : std::max<int64_t>(int64_t(min) + a.base_vertex, 0);
        int64_t high = vs.fetch_anywhere ? UINT32_MAX : std::max<int64_t>(int64_t(max) + a.base_vertex + 1, 0);
        uint64_t first = std::max<uint64_t>(uint64_t(low) * stride, sf.first);
        uint64_t end = std::min<uint64_t>(uint64_t(high) * stride, sf.size);
        if (end <= first) continue;
        if (owner == k) save("stream", k, sf.data + (first - sf.first), end - first);
        std::fprintf(out, "     vfetch %zu in %04u_stream_%zu.bin from byte %llu\n", k, step, owner,
                     static_cast<unsigned long long>(first));
    }
}

// a factory made before Windows HDR was switched no longer tells
HdrDisplay UpdateHdrDisplay() {
    static Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    static HMONITOR last = nullptr;
    static HdrDisplay display;
    HMONITOR mon = MonitorFromWindow(static_cast<HWND>(app::Window()), MONITOR_DEFAULTTONEAREST);
    if (factory && mon == last && factory->IsCurrent()) return display;
    last = mon;
    if (!factory || !factory->IsCurrent()) {
        factory.Reset();
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return display = {};
    }
    DXGI_OUTPUT_DESC1 desc{};
    bool found = FindOutput(factory.Get(), mon, desc);
    HdrDisplay fresh;
    fresh.on = found && desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    if (found && desc.MaxLuminance > 0 && desc.MaxLuminance <= kMaxPeakNits) fresh.peak = desc.MaxLuminance;
    fresh.paper = SdrWhiteNits(mon, fresh.paper);
    display = fresh;
    g_hdr_on = display.on;
    LOGR("Display HDR: %s, peak %.0f nits, SDR white %.0f nits", display.on ? "on" : "off", display.peak,
         display.paper);
    return display;
}

namespace {

// Machado 2009 at full severity; prot-, deuter-, tritanopia
constexpr float kColourBlindSimulate[3][9] = {
    {0.152286f, 1.052583f, -0.204868f, 0.114503f, 0.786281f, 0.099216f, -0.003882f, -0.048116f, 1.051998f},
    {0.367322f, 0.860646f, -0.227968f, 0.280085f, 0.672501f, 0.047413f, -0.011820f, 0.042940f, 0.968881f},
    {1.255528f, -0.076749f, -0.178779f, -0.078411f, 0.930809f, 0.147602f, 0.004733f, 0.691367f, 0.303900f},
};
constexpr float kColourBlindShift[3][9] = {
    {0, 0, 0, 0.7f, 1, 0, 0.7f, 0, 1},
    {0, 0, 0, 0.7f, 1, 0, 0.7f, 0, 1},
    {1, 0, 0.7f, 0, 1, 0.7f, 0, 0, 0},
};

// Fidaner's daltonize; false when off
bool ColourBlindMatrix(float m[9]) {
    uint32_t mode = std::min(app::Get().colour_blind, 3u);
    if (!mode) return false;
    const float* sim = kColourBlindSimulate[mode - 1];
    const float* shift = kColourBlindShift[mode - 1];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            float lost = 0;
            for (int k = 0; k < 3; k++) lost += shift[r * 3 + k] * (float(k == c) - sim[k * 3 + c]);
            m[r * 3 + c] = float(r == c) + lost;
        }
    }
    return true;
}

}  // namespace

bool FrameColour(float rows[12]) {
    float m[9];
    auto matrix = app::kGame.frame_colour ? app::kGame.frame_colour : ColourBlindMatrix;
    if (!matrix(m)) return false;
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) rows[r * 4 + c] = m[r * 3 + c];
        rows[r * 4 + 3] = 1;
    }
    return true;
}

bool HdrOn() { return g_hdr_on; }

// gamma 2.2 SDR, inverse Reinhard on luminance
const char kHdr10Hlsl[] = R"(
cbuffer P : register(b1) { float4 p0; float4 p1; };
Texture2D frame : register(t0);
Texture2D ui : register(t1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = t;
    return o;
}
static const float3 kLum = float3(0.2126, 0.7152, 0.0722);
static const float3x3 k709To2020 = {0.6274, 0.3293, 0.0433, 0.0691, 0.9195, 0.0114, 0.0164, 0.0880, 0.8956};
// sRGB's linear toe lifts the darks; Windows decodes SDR with it (p0.z)
float3 to_linear(float3 c) {
    if (p0.z <= 0) return pow(c, 2.2);
    return lerp(c / 12.92, pow((c + 0.055) / 1.055, 2.4), step(0.04045, c));
}
float3 expand(float3 c, float most) { return c / (1 - dot(c, kLum) * (1 - 1 / most)); }
float3 pq(float3 nits) {
    float3 y = pow(saturate(nits / 10000), 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * y) / (1 + 18.6875 * y), 78.84375);
}
float4 hdr10(O i) : SV_Target {
    int3 px = int3(i.p.xy, 0);
    float3 f = min(expand(to_linear(saturate(frame.Load(px).rgb)), max(p0.y / p0.x, 1)) * p0.x, p0.y);
    float4 u = ui.Load(px);
    float3 panel = to_linear(u.a > 0 ? saturate(u.rgb / u.a) : 0) * p0.x;
    return float4(pq(mul(k709To2020, lerp(f, panel, u.a))), 1);
}
)";

}  // namespace gpu
