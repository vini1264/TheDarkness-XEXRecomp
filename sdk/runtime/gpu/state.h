#pragma once
#include <cstdint>
#include <cstring>

#include "gpu/shaders.h"

// The title's D3D state for a draw: registers, constants, fetches
namespace gpu {

enum : uint32_t {
    kRegFirst = 0x2000,
    kRbSurfaceInfo = 0x2000,
    kRbColorInfo = 0x2001,
    kRbDepthInfo = 0x2002,
    kRbColor1Info = 0x2003,
    kPaScWindowOffset = 0x2080,
    kPaScWindowScissorTl = 0x2081,
    kPaScWindowScissorBr = 0x2082,
    kVgtMultiPrimIbResetIndx = 0x2103,
    kRbColorMask = 0x2104,
    kRbBlendRed = 0x2105,
    kRbStencilRefMaskBf = 0x210C,
    kRbStencilRefMask = 0x210D,
    kRbAlphaRef = 0x210E,
    kPaClVportXScale = 0x210F,
    kRbDepthControl = 0x2200,
    kRbBlendControl0 = 0x2201,
    kRbColorControl = 0x2202,
    kPaClClipCntl = 0x2204,
    kPaSuScModeCntl = 0x2205,
    kPaClVteCntl = 0x2206,
    kRbBlendControl1 = 0x2209,
    kPaSuPointSize = 0x2280,
    kPaSuPointMinmax = 0x2281,
    kPaSuVtxCntl = 0x2302,
    kPaSuPolyOffsetFrontScale = 0x2380,
    kRegCount = 0x400,
};

struct Shader;

struct Rect {
    int32_t x1, y1, x2, y2;
};

struct StateRest {
    uint64_t kept_regs[2] = {~0ull, ~0ull};  // a bit per 8 regs
    uint64_t changed_regs[2] = {~0ull, ~0ull};
    // guest memory, big endian
    const uint8_t* consts = nullptr;
    const uint8_t* bools = nullptr;
    const uint8_t* loops = nullptr;
    const uint8_t* fetch = nullptr;
    Shader* vs = nullptr;
    Shader* ps = nullptr;
    ShaderOptions link;
    // predicated tiling extent, else 0
    uint32_t tiled_width = 0;
    uint32_t tiled_height = 0;
    Rect predicated{};  // empty for all
    float clip_planes[6][4] = {};  // clip space
};

struct State : StateRest {
    uint32_t regs[kRegCount] = {};

    uint32_t Reg(uint32_t r) const { return regs[r - kRegFirst]; }
    float RegF(uint32_t r) const {
        float f;
        std::memcpy(&f, &regs[r - kRegFirst], 4);
        return f;
    }
};

enum : uint32_t {
    kPrimPointList = 1,
    kPrimLineList = 2,
    kPrimLineStrip = 3,
    kPrimTriangleList = 4,
    kPrimTriangleFan = 5,
    kPrimTriangleStrip = 6,
    kPrimRectList = 8,
    kPrimLineLoop = 12,
    kPrimQuadList = 13,
};

struct StreamFetch {
    const uint8_t* data = nullptr;
    uint32_t first = 0;
    uint32_t size = 0;
    uint32_t endian = 0;
    VertexFetchConstant fetch;
};

// a host's constant bias scales with a float depth, the console's does not
inline float DepthOffset(const State& s) {
    bool biased = s.Reg(kPaSuScModeCntl) >> 11 & 3;
    return g_title_depth && biased ? s.RegF(kPaSuPolyOffsetFrontScale + 1) : 0;
}

struct DrawArgs {
    uint32_t prim = kPrimTriangleList;
    uint32_t count = 0;
    uint32_t start = 0;
    const uint8_t* indices = nullptr;
    bool index32 = false;
    uint32_t index_endian = 0;
    int32_t base_vertex = 0;
    const StreamFetch* streams = nullptr;
    StreamFetch corners;  // tessellated: the shader's last fetch
    bool fenced = false;  // kept until a fence past the draw passes
    bool joined = false;  // indices of several draws, copied from the title's memory
    bool both_faces = false;  // quads made from a rectangle list: the console culls no rectangle
    uint64_t fences = 0;

    bool IndicesStay() const { return fenced && !joined; }
};

enum : uint32_t { kClearColors = 0xF, kClearZ = 0x10, kClearStencil = 0x20 };

struct ResolveArgs {
    uint32_t source = 0;
    Rect rect{};
    uint32_t dst_base = 0;
    uint32_t dst_format = 6;
    uint32_t dst_pitch = 0;
    uint32_t dst_height = 0;
    int32_t dst_x = 0;
    int32_t dst_y = 0;
    uint32_t dst_faces = 1;  // 6 for a cube
    uint32_t dst_face = 0;
    uint32_t dst_levels = 1;  // the texture's mip levels
    uint32_t dst_level = 0;
    bool swap = false;
    int32_t exp_bias = 0;  // scaled by 2^this
    uint32_t dst_number = 0;  // RB_COPY_DEST_INFO number: 0 unorm, 1 snorm, 2 uint, 3 sint, 7 float
    int32_t dst_exp_adjust = 0;  // the destination fetch's, integer texels read times 2 to it
    uint32_t clear = 0;
    float clear_color[4] = {};
    float clear_z = 1;
    uint32_t clear_stencil = 0;
};

// D3DX surface copy; empty rect = whole
struct CopyArgs {
    uint32_t src[6] = {};
    uint32_t dst[6] = {};
    Rect src_rect{};
    Rect dst_rect{};
};

}  // namespace gpu
