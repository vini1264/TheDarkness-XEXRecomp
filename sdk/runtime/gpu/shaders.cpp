#include "gpu/shaders.h"

#include <algorithm>
#include <bitset>
#include <cctype>
#include <cstdarg>
#include <cstdio>

#include "gpu/backend.h"

namespace gpu {

namespace {

std::string F(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return buf;
}

uint32_t Bits(uint32_t v, uint32_t at, uint32_t n) { return v >> at & ((1u << n) - 1); }
int32_t SignedBits(uint32_t v, uint32_t at, uint32_t n) { return int32_t(Bits(v, at, n) << (32 - n)) >> (32 - n); }

constexpr const char* kComp = "xyzw";

enum : uint32_t {
    kCfExec = 1,
    kCfExecEnd = 2,
    kCfCondExec = 3,
    kCfCondExecEnd = 4,
    kCfCondPredExec = 5,
    kCfCondPredExecEnd = 6,
    kCfLoopStart = 7,
    kCfLoopEnd = 8,
    kCfCondCall = 9,
    kCfReturn = 10,
    kCfCondJmp = 11,
    kCfCondExecPredClean = 13,
    kCfCondExecPredCleanEnd = 14,
};

// 48 bits, two packed in three dwords
struct Cf {
    uint64_t bits = 0;

    uint32_t Op() const { return uint32_t(bits >> 44); }
    uint32_t Address() const { return uint32_t(bits & 0xFFF); }
    uint32_t Count() const { return uint32_t(bits >> 12 & 7); }
    uint32_t Serialize() const { return uint32_t(bits >> 16 & 0xFFF); }  // 2 bits per instruction, bit 0 fetch
    uint32_t Target() const { return uint32_t(bits & 0x1FFF); }
    bool Unconditional() const { return bits >> 13 & 1; }
    bool OnPredicate() const { return bits >> 14 & 1; }
    uint32_t LoopId() const { return uint32_t(bits >> 16 & 31); }
    uint32_t BoolIndex() const { return uint32_t(bits >> 34 & 0xFF); }
    bool Condition() const { return bits >> 42 & 1; }

    bool IsExec() const {
        uint32_t op = Op();
        return (op >= kCfExec && op <= kCfCondPredExecEnd) || op == kCfCondExecPredClean ||
               op == kCfCondExecPredCleanEnd;
    }
    bool EndsShader() const {
        uint32_t op = Op();
        return op == kCfExecEnd || op == kCfCondExecEnd || op == kCfCondPredExecEnd || op == kCfCondExecPredCleanEnd;
    }
    bool Branches() const {
        uint32_t op = Op();
        return op == kCfLoopStart || op == kCfLoopEnd || op == kCfCondCall || op == kCfReturn || op == kCfCondJmp;
    }
};

std::vector<Cf> ParseControlFlow(const uint32_t* code, size_t dwords) {
    std::vector<Cf> cfs;
    size_t limit = dwords / 3;
    for (size_t i = 0; i / 2 < limit; i++) {
        const uint32_t* g = code + i / 2 * 3;
        Cf cf;
        if (i % 2 == 0) cf.bits = g[0] | uint64_t(g[1] & 0xFFFF) << 32;
        else cf.bits = (g[1] >> 16) | uint64_t(g[2]) << 16;
        if (cf.IsExec() && cf.Count()) limit = std::min<size_t>(limit, cf.Address());
        cfs.push_back(cf);
    }
    return cfs;
}

enum : uint32_t {
    kAdd = 0,
    kMul = 1,
    kMax = 2,
    kMin = 3,
    kSetE = 4,
    kSetGt = 5,
    kSetGte = 6,
    kSetNe = 7,
    kFrac = 8,
    kTrunc = 9,
    kFloor = 10,
    kMulAdd = 11,
    kCndE = 12,
    kCndGte = 13,
    kCndGt = 14,
    kDot4 = 15,
    kDot3 = 16,
    kDot2Add = 17,
    kCube = 18,
    kMax4 = 19,
    kPredSetEPush = 20,
    kPredSetNePush = 21,
    kPredSetGtPush = 22,
    kPredSetGtePush = 23,
    kKillE = 24,
    kKillGt = 25,
    kKillGte = 26,
    kKillNe = 27,
    kDst = 28,
    kMaxA = 29,
};

enum : uint32_t {
    kAddS = 0,
    kAddPrev = 1,
    kMulS = 2,
    kMulPrev = 3,
    kMulPrev2 = 4,
    kMaxS = 5,
    kMinS = 6,
    kSetES = 7,
    kSetGtS = 8,
    kSetGteS = 9,
    kSetNeS = 10,
    kFracS = 11,
    kTruncS = 12,
    kFloorS = 13,
    kExpIeee = 14,
    kLogClamp = 15,
    kLogIeee = 16,
    kRecipClamp = 17,
    kRecipFf = 18,
    kRecipIeee = 19,
    kRecipSqClamp = 20,
    kRecipSqFf = 21,
    kRecipSqIeee = 22,
    kMaxAS = 23,
    kMaxAFloorS = 24,
    kSubS = 25,
    kSubPrev = 26,
    kPredSetE = 27,
    kPredSetNe = 28,
    kPredSetGt = 29,
    kPredSetGte = 30,
    kPredSetInv = 31,
    kPredSetPop = 32,
    kPredSetClr = 33,
    kPredSetRestore = 34,
    kKillES = 35,
    kKillGtS = 36,
    kKillGteS = 37,
    kKillNeS = 38,
    kKillOne = 39,
    kSqrtIeee = 40,
    kMulConst0 = 42,
    kMulConst1 = 43,
    kAddConst0 = 44,
    kAddConst1 = 45,
    kSubConst0 = 46,
    kSubConst1 = 47,
    kSin = 48,
    kCos = 49,
    kRetainPrev = 50,
};

uint32_t VectorOperands(uint32_t op) {
    switch (op) {
        case kFrac:
        case kTrunc:
        case kFloor:
        case kMax4:
            return 1;
        case kMulAdd:
        case kCndE:
        case kCndGte:
        case kCndGt:
        case kDot2Add:
            return 3;
        default:
            return 2;
    }
}

bool ScalarReadsSource(uint32_t op) { return op != kRetainPrev && op != kPredSetClr; }
bool ScalarConstOp(uint32_t op) { return op >= kMulConst0 && op <= kSubConst1; }

struct Alu {
    uint32_t w0, w1, w2;

    uint32_t VectorDest() const { return Bits(w0, 0, 6); }
    bool VectorDestRel() const { return Bits(w0, 6, 1); }
    bool AbsConstants() const { return Bits(w0, 7, 1); }
    uint32_t ScalarDest() const { return Bits(w0, 8, 6); }
    bool ScalarDestRel() const { return Bits(w0, 14, 1); }
    bool Export() const { return Bits(w0, 15, 1); }
    uint32_t VectorMask() const { return Bits(w0, 16, 4); }
    uint32_t ScalarMask() const { return Bits(w0, 20, 4); }
    bool VectorClamp() const { return Bits(w0, 24, 1); }
    bool ScalarClamp() const { return Bits(w0, 25, 1); }
    uint32_t ScalarOp() const { return Bits(w0, 26, 6); }
    uint32_t Swizzle(int n) const { return Bits(w1, 24 - 8 * n, 8); }
    bool Negate(int n) const { return Bits(w1, 27 - n, 1); }
    uint32_t Reg(int n) const { return Bits(w2, 24 - 8 * n, 8); }
    bool IsReg(int n) const { return Bits(w2, 32 - n, 1); }
    bool Predicated() const { return Bits(w1, 28, 1); }
    bool PredCondition() const { return Bits(w1, 27, 1); }
    bool ConstRelToA0() const { return Bits(w1, 29, 1); }
    bool ConstRel(int slot) const { return Bits(w1, 31 - slot, 1); }
    uint32_t VectorOp() const { return Bits(w2, 24, 5); }
};

enum : uint32_t {
    kVertexFetch = 0,
    kTextureFetch = 1,
    kGetBorderColorFrac = 16,
    kGetCompTexLod = 17,
    kGetGradients = 18,
    kGetWeights = 19,
    kSetTexLod = 24,
    kSetGradientsH = 25,
    kSetGradientsV = 26,
};

struct Fetch {
    uint32_t w0, w1, w2;

    uint32_t Op() const { return Bits(w0, 0, 5); }
    uint32_t Src() const { return Bits(w0, 5, 6); }
    bool SrcRel() const { return Bits(w0, 11, 1); }
    uint32_t Dst() const { return Bits(w0, 12, 6); }
    bool DstRel() const { return Bits(w0, 18, 1); }
    uint32_t DstSwizzle() const { return Bits(w1, 0, 12); }  // 0-3, 4 zero, 5 one, 7 kept
    bool Predicated() const { return Bits(w1, 31, 1); }
    bool PredCondition() const { return Bits(w2, 31, 1); }
    // 3 two-dword constants per fetch slot
    uint32_t VertexConst() const { return Bits(w0, 20, 5) * 3 + Bits(w0, 25, 2); }
    uint32_t IndexComponent() const { return Bits(w0, 30, 2); }
    bool IndexRounded() const { return Bits(w1, 15, 1); }  // to the nearest vertex, else cut down
    // vertex: D3D patches it to the declaration's
    uint32_t VertexOffset() const { return Bits(w2, 8, 22) * 4; }
    uint32_t VertexStride() const { return Bits(w2, 0, 8) * 4; }
    bool VertexMini() const { return Bits(w1, 30, 1); }  // takes the stride of the full fetch before it
    uint32_t VertexFormat() const {
        uint32_t f = Bits(w1, 16, 6) | Bits(w1, 24, 6) << 10;
        if (Bits(w1, 12, 1)) f |= kFetchSigned;
        if (Bits(w1, 13, 1)) f |= kFetchInteger;
        return f;
    }
    uint32_t TextureConst() const { return Bits(w0, 20, 5); }
    bool Unnormalized() const { return Bits(w0, 25, 1); }
    uint32_t CoordComponent(int i) const { return Bits(w0, 26 + 2 * i, 2); }
    uint32_t MagFilter() const { return Bits(w1, 12, 2); }
    uint32_t MinFilter() const { return Bits(w1, 14, 2); }
    uint32_t MipFilter() const { return Bits(w1, 16, 2); }
    uint32_t Aniso() const { return Bits(w1, 18, 3); }
    bool RegisterLod() const { return Bits(w1, 29, 1); }
    bool RegisterGradients() const { return Bits(w2, 0, 1); }
    float LodBias() const { return SignedBits(w2, 2, 7) / 16.0f; }
    uint32_t Dimension() const { return Bits(w2, 14, 2); }
    int32_t Offset(int axis) const { return SignedBits(w2, 16 + 5 * axis, 5); }  // half texels
};

enum : uint32_t { kDim1D = 0, kDim2D = 1, kDim3D = 2, kDimCube = 3 };

constexpr uint32_t kExportPosition = 62;
constexpr uint32_t kExportPointSize = 63;
constexpr uint32_t kExportDepth = 61;
constexpr uint32_t kExportAddress = 32;
constexpr uint32_t kExportData = 33;  // to 37
constexpr uint32_t kExportDataCount = 5;
constexpr uint32_t kInterpolators = 16;
constexpr uint32_t kColorTargets = 4;

const ShaderHooks& Hooks() {
    static const ShaderHooks plain;
    return g_shader_hooks ? *g_shader_hooks : plain;
}

const char* kPrelude = R"(cbuffer Consts : register(b0) { float4 c[256]; };
cbuffer Flow : register(b1) { uint4 g_bools[2]; uint4 g_loops[8]; };
cbuffer Draw : register(b2) {
    float4 g_ndc_scale;
    float4 g_ndc_offset;
    uint g_alpha_func;
    float g_alpha_ref;
    float g_vpos_scale;
    uint g_vtx_fmt;
)";
// gradients from the triangle's vertices, host ones are too coarse
const char* kGradients = R"(static float4 g_in[16];
static float4 g_dx[16];
static float4 g_dy[16];
float2 Gradient(float v) {
    float2 d = float2(ddx(v), ddy(v));
    [unroll] for (uint k = 0; k < 16; k++) {
        [unroll] for (uint c = 0; c < 4; c++) {
            if (asuint(v) == asuint(g_in[k][c])) d = float2(g_dx[k][c], g_dy[k][c]);
        }
    }
    return d;
}
float4 Gradients(float2 v) {
    float2 x = Gradient(v.x);
    float2 y = Gradient(v.y);
    return float4(x, y);
}
)";

// the console's texel, then the host texel in it
const char* kPointTexel = R"(float2 PointTexel(float2 uv, float2 size, float s, float q, bool depth) {
    float2 dx = ddx_fine(uv);
    float2 dy = ddy_fine(uv);
    bool aligned = abs(dx.y) + abs(dy.x) <= 1e-3 * (abs(dx.x) + abs(dy.y));
    // most of a shadow's taps skip the rest
    [branch] if (depth && !aligned) return (floor(uv * size / s + 1.0 / 1024) * s + 0.5 + q) / size;
    float2 at = floor(g_pixel) - q;
    // s is 1 for half pixel centres: host texels line up already
    float2 sub = s == 1 ? 0 : at - round(at * g_vpos_scale) / g_vpos_scale;
    float2 back = dx * sub.x + dy * sub.y;
    float2 title = floor((uv - back) * size / s + 1.0 / 1024);
    return (title * s + 0.5 + q) / size + back;
}
)";
// 1:1 title copies and shrinking scene copies read at the title pixel's centre
const char* kTitleTexel = R"(float2 TitleTexel(float2 uv, float2 size, bool resolved, bool copy) {
    float2 dx = ddx_fine(uv);
    float2 dy = ddy_fine(uv);
    float k = g_vpos_scale;
    float e = k * 1e-3;
    bool level = k != 1 && abs(dx.y * size.y) < e && abs(dy.x * size.x) < e;
    // title texels a title pixel
    float2 span = abs(float2(dx.x, dy.y) * size) / (resolved ? 1 : k);
    // a radial blur's taps step a little under a texel
    bool2 one = abs(span - 1) < (resolved ? 0 : copy ? 0.1 : 1e-3);
    bool2 shrinks = abs(span - max(round(span), 2)) < (copy && k < 1 ? 1e-2 : 0);
    // a blur's taps held at the screen's edge vary on one axis only
    bool on = level && (all(one) || copy);
    float2 at = floor(g_pixel);
    float2 pos = at + 0.5 + g_centre_shift;
    float2 d = (floor(pos * k + 1e-3) + 0.5) / k - pos;
    float2 shift = dx * d.x + dy * d.y;
    return on ? uv + select(one, shift, select(shrinks, shift, (float2)0)) : uv;
}
)";
// a halved scene copy: the mean of the console's 2x2 texels
const char* kShrunkTexel = R"(float4 ShrunkTexel(Texture2D<float4> t, SamplerState s, float2 uv, float2 size, float2 dx, float2 dy) {
    float2 span = abs(float2(dx.x, dy.y)) * size;
    [branch] if (min(span.x, span.y) < 1.99) return t.SampleGrad(s, uv, dx, dy);
    float side = 2 / g_vpos_scale;
    int n = (int)ceil(side / 2 - 1e-3);
    float step = side / n;
    float4 c = 0;
    [loop] for (int i = 0; i < n * n; i++) {
        float2 from = uv * size - side / 2 + step * float2(i % n, i / n);
        float2 first = floor(from + 0.01);
        // texels covered in the second of two
        float2 part = from + step - first - 1;
        float2 at = select(part < 1.01, first + 0.5 + max(part, 0) / step, from + step / 2);
        c += t.SampleLevel(s, at / size, 0);
    }
    return c / (n * n);
}
)";
// the console's gamma: four straight pieces, 10 bits out
const char* kLinear = R"(float4 Linear(float4 c, uint mask) {
    float4 g = saturate(c) * 255;
    float4 mid = 4 * g - 256;
    float4 top = 8 * g - 1024;
    float4 l = max(g, 2 * g - 64);
    l = lerp(l, mid + floor(mid / 256), step(96, g));
    l = lerp(l, top + floor(top / 128), step(192, g));
    return lerp(c, saturate(l / 1023), float4(mask & 1, mask >> 1 & 1, mask >> 2 & 1, mask >> 3 & 1));
}
)";
// averages title texels so blurs keep their width at scale
const char* kWideTap = R"(float4 WideTap(Texture2D<float4> t, SamplerState s, float2 uv, float2 size, bool blur) {
    float2 foot = max(abs(ddx_fine(uv)), abs(ddy_fine(uv))) * size;
    float texels = max(foot.x, foot.y);  // host texels a pixel
    bool smaller = texels >= 1.5;
    // a magnified read stays as it is, and so does a 1:1 read that is no blur
    if (!smaller && !(blur && texels > 0.75)) return t.SampleLevel(s, uv, 0);
    float span = smaller ? 3 : 1;
    int n = (int)ceil(span * g_wide_scale / (smaller ? 2 : 1));
    float2 gap = span * g_wide_scale / (n * size);
    float4 c = 0;
    for (int y = 0; y < n; y++) {
        for (int x = 0; x < n; x++) c += t.SampleLevel(s, uv + gap * (float2(x, y) - (n - 1) * 0.5), 0);
    }
    return c / (n * n);
}
)";

const char* kPreludeEnd = R"(    float4 g_clip[6];
    int g_base_vertex;
    float g_input_shift;
    uint g_resolved_ps;
    float g_resolve_shift;
    uint4 g_vs_samplers[8];
    uint4 g_ps_samplers[8];
    uint g_point_ps;
    uint g_wide_ps;
    float g_wide_scale;
    uint g_points;
    float2 g_point_size;
    float2 g_point_limit;
    float2 g_point_ndc;
    uint g_depth_ps;
    float g_resolve_centred;
    float4 g_color_exp;
    uint g_snap_centres;
    uint g_float10;
    uint g_blur_ps;
    float g_centre_shift;
    uint g_copies_ps;
    uint3 g_spare;
    uint4 g_vs_link;
    uint4 g_vs_exp[4];
    uint4 g_ps_exp[4];
};

// a fetch's exponent adjust as RuntimeOptions packs it: 2^n on the components it scales, the gamma ones above them
float4 ExpScale(uint e) {
    float s = exp2(float(int(e << 24) >> 24));
    return float4((e & 0x100) ? s : 1, (e & 0x200) ? s : 1, (e & 0x400) ? s : 1, (e & 0x800) ? s : 1);
}

static float4 r[64];
static float ps;
static bool p;
static int a0;
static int aL;
static float lod;
static float4 grad_h;
static float4 grad_v;
static const float kFltMax = 3.402823466e38;

bool BoolConst(uint i) { return ((g_bools[i >> 7][(i >> 5) & 3] >> (i & 31)) & 1) != 0; }
uint LoopConst(uint i) { return g_loops[i >> 2][i & 3]; }

// the console's multiply: zero or a denormal times anything is zero
float xmul(float a, float b) { return (a == 0 || b == 0) ? 0 : a * b; }
float4 xmul(float4 a, float4 b) { return select(or(a == 0, b == 0), (float4)0, a * b); }
float xdot4(float4 a, float4 b) { float4 m = xmul(a, b); return m.x + m.y + m.z + m.w; }
float xdot3(float4 a, float4 b) { float4 m = xmul(a, b); return m.x + m.y + m.z; }
float xdot2(float4 a, float4 b) { float4 m = xmul(a, b); return m.x + m.y; }
int AddressReg(float v) { return clamp(int(floor(v + 0.5)), -256, 255); }

// s1 is the vector as zzxy: tc, sc, twice the major axis, face
float4 Cube(float4 s1) {
    float3 v = float3(s1.z, s1.w, s1.x);
    float3 m = abs(v);
    if (m.z >= m.x && m.z >= m.y) return float4(-v.y, v.z < 0 ? -v.x : v.x, 2 * v.z, v.z < 0 ? 5 : 4);
    if (m.y >= m.x) return float4(v.y < 0 ? -v.z : v.z, v.x, 2 * v.y, v.y < 0 ? 3 : 2);
    return float4(-v.y, v.x < 0 ? v.z : -v.z, 2 * v.x, v.x < 0 ? 1 : 0);
}

// a cube fetch's sc and tc, 1 to 2 across the face, and its face back to a direction
float3 CubeDir(float3 c) {
    float s = c.x * 2 - 3;
    float t = c.y * 2 - 3;
    switch (uint(c.z)) {
        case 0: return float3(1, -t, -s);
        case 1: return float3(-1, -t, s);
        case 2: return float3(s, 1, t);
        case 3: return float3(s, -1, -t);
        case 4: return float3(s, -t, 1);
        default: return float3(-s, -t, -1);
    }
}
)";

// FXC lacks HLSL 2021 select/or; ?: and || are per component
const char* kDxbcPrelude = R"(#define select(c, a, b) ((c) ? (a) : (b))
#define or(a, b) ((a) || (b))
cbuffer Swizzles : register(b4) { uint4 g_swizzles[8]; };
float4 Swizzled(float4 v, uint t) {
    uint m = g_swizzles[t >> 2][t & 3];
    // xyzw: picking from an array is slow
    [branch] if (m == 0x688) return v;
    float c[6] = {v.x, v.y, v.z, v.w, 0, 1};
    return float4(c[m & 7], c[(m >> 3) & 7], c[(m >> 6) & 7], c[(m >> 9) & 7]);
}
)";

const char* kVertexPrelude = R"(cbuffer Fetch : register(b3) { uint4 g_vfetch[32]; };
ByteAddressBuffer g_vertices : register(t0, space1);

static float4 o_pos;
static float4 o_pts;
static float4 o[16];

// down to VertexFetch without branches: Intel Arc misreads vertices with them
uint4 Swap(uint4 v, uint endian) {
    uint4 halves = (v << 16) | (v >> 16);
    uint4 bytes = ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
    uint4 both = (bytes << 16) | (bytes >> 16);
    return select((bool4)(endian == 1), bytes,
                  select((bool4)(endian == 2), both, select((bool4)(endian == 3), halves, v)));
}

// bits of v from at, flags bit 0 signed, bit 1 integer (else normalized)
float4 Comp(uint4 v, uint4 at, uint4 bits, uint flags) {
    bool4 whole = (flags & 2) != 0;
    bool4 is_signed = (flags & 1) != 0;
    uint4 u = (v >> at) & ((1u << bits) - 1);
    float4 n = select(is_signed, float4(int4(u << (32 - bits)) >> int4(32 - bits)), float4(u));
    float4 top = float4((1u << select(is_signed, bits - 1, bits)) - 1);
    // a divide alone may miss 1
    return select(whole, n, select(n == top, (float4)1, max(n / top, -1.0)));
}

float4 Comp32(uint4 v, uint flags) {
    float4 s = float4(int4(v));
    bool4 whole = (flags & 2) != 0;
    return select((bool4)((flags & 1) != 0), select(whole, s, max(s / 2147483647.0, -1.0)),
                  select(whole, float4(v), float4(v) / 4294967295.0));
}

float Pick(float4 v, uint s) {
    return select(s == 0, v.x, select(s == 1, v.y, select(s == 2, v.z, select(s == 3, v.w, select(s == 5, 1.0, 0.0)))));
}

)";

// xmul as Vulkan drivers make one instruction; see KeepRounding
const char* kKnownMultiply = R"(float xmul(float a, float b) { return select(b == 0, 0, a) * select(a == 0, 0, b); }
float4 xmul(float4 a, float4 b) { return select(b == 0, (float4)0, a) * select(a == 0, (float4)0, b); }
)";

const char* kAnyLayout = R"(float4 VertexFetch(uint k, float index) {
    uint4 d = g_vfetch[k];
)";

const char* kKnownLayout = R"(float4 VertexFetch(uint k, float index, uint format, uint swizzle) {
    uint4 d = uint4(g_vfetch[k].xy, format, swizzle);
)";

const char* kVertexFetchBody = R"(    uint at = d.x + uint(max(int(round(index)), 0)) * d.y;
    uint fmt = d.z & 63;
    uint fl = (d.z >> 6) & 3;
    uint endian = (d.z >> 8) & 3;
    uint4 w = Swap(g_vertices.Load4(at), endian);
    bool half_float = fmt == 31 | fmt == 32;
    bool full_float = fmt == 36 | fmt == 37 | fmt == 38 | fmt == 57;
    bool full = fmt == 33 | fmt == 34 | fmt == 35;
    // packed: 6 is 8888, 7 2101010, 16 101111, 17 111110, 25 and 26 16s
    uint4 from = uint4(0, 8, 16, 24);
    uint4 bits = 8;
    from = select((bool4)(fmt == 7), uint4(0, 10, 20, 30), from);
    bits = select((bool4)(fmt == 7), uint4(10, 10, 10, 2), bits);
    from = select((bool4)(fmt == 16), uint4(0, 11, 22, 0), from);
    bits = select((bool4)(fmt == 16), uint4(11, 11, 10, 8), bits);
    from = select((bool4)(fmt == 17), uint4(0, 10, 21, 0), from);
    bits = select((bool4)(fmt == 17), uint4(10, 11, 11, 8), bits);
    from = select((bool4)(fmt == 25 | fmt == 26), uint4(0, 16, 0, 16), from);
    bits = select((bool4)(fmt == 25 | fmt == 26), (uint4)16, bits);
    float4 v = Comp(select((bool4)(fmt == 26), w.xxyy, w.xxxx), from, bits, fl);
    v = select((bool4)full, Comp32(w, fl), v);
    v = select((bool4)half_float, f16tof32(uint4(w.x, w.x >> 16, w.y, w.y >> 16)), v);
    v = select((bool4)full_float, asfloat(w), v);
    // the components the format has
    bool four = fmt == 6 | fmt == 7 | fmt == 26 | fmt == 32 | fmt == 35 | fmt == 38;
    bool three = four | fmt == 16 | fmt == 17 | fmt == 57;
    bool two = three | fmt == 25 | fmt == 31 | fmt == 34 | fmt == 37;
    bool one = two | fmt == 33 | fmt == 36;
    v = select(bool4(one, two, three, four), v, float4(0, 0, 0, 1));
    int exp_adjust = int(d.z << 16) >> 26;
    v *= select(!half_float & !full_float & (exp_adjust != 0), exp2(float(exp_adjust)), 1.0);
    return float4(Pick(v, d.w & 7), Pick(v, (d.w >> 3) & 7), Pick(v, (d.w >> 6) & 7), Pick(v, (d.w >> 9) & 7));
}

)";

const char* kPixelPrelude = R"(static float4 oC[4];
static float oDepth;

)";

// four floats an element (memexport.h); y: 2^23 + index
const char* kExportPrelude = R"(RWByteAddressBuffer g_exports : register(u0, space3);
static float4 g_export_at;
static float4 g_export_data[5];
void Export(uint i) {
    uint index = asuint(g_export_at.y) - 0x4B000000 + i;
    if (index < (asuint(g_export_at.w) & 0x7FFFFF)) g_exports.Store4(index * 16, asuint(g_export_data[i]));
}

)";

const char* kNoExportPrelude = R"(static float4 g_export_at;
static float4 g_export_data[5];
void Export(uint i) {}

)";

// motion vertex shader: runs again over last frame's constants
const char* kMotionPrelude = R"(cbuffer PrevConsts : register(b5) { float4 cp[256]; };
cbuffer Motion : register(b6) {
    row_major float4x4 g_reproject;
    uint g_prev;  // 0 none, 1 last frame's constants, 2 still in the world, 3 still on screen
};

void Restart(float index) {
    [unroll] for (uint k = 0; k < 64; k++) r[k] = 0;
    r[0].x = index;
    ps = 0;
    p = false;
    a0 = 0;
    aL = 0;
    lod = 0;
    grad_h = 0;
    grad_v = 0;
    o_pos = 0;
    o_pts = 0;
    pn = false;
    pn_set = false;
    a0n = 0;
    a0n_set = false;
}

float4 HostClip(float4 pos) {
    pos.xyz = pos.xyz * g_ndc_scale.xyz + g_ndc_offset.xyz * pos.w;
    return pos;
}
)";

std::string PrevBody(const std::string& body) {
    std::string out;
    out.reserve(body.size() + body.size() / 8);
    for (size_t i = 0; i < body.size(); i++) {
        bool starts = i == 0 || !(std::isalnum(uint8_t(body[i - 1])) || body[i - 1] == '_');
        if (starts && body.compare(i, 2, "c[") == 0) {
            out += "cp";
            continue;
        }
        out += body[i];
    }
    return out;
}

class Translator {
public:
    Translator(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt, ShaderInfo& info,
               ShaderTarget target, const FetchLayouts& layouts)
        : stage_(stage), code_(code), dwords_(dwords), opt_(opt), info_(info), target_(target), layouts_(layouts) {}

    std::string Translate();

private:
    bool Pixel() const { return stage_ == ShaderStage::Pixel; }
    bool Dxbc() const { return target_ == ShaderTarget::Dxbc; }
    bool Spirv() const { return target_ == ShaderTarget::Spirv; }
    bool TitleDepth() const { return opt_.title_depth || g_title_depth; }
    bool Barycentric() const { return Pixel() && opt_.barycentrics && target_ != ShaderTarget::Dxbc; }
    // SPIR-V: one set per stage
    std::string Slot(char kind, uint32_t i) const {
        if (!Spirv()) return F("%c%u", kind, i);
        return F("%c%u, space%u", kind, i, Pixel() ? 2u : 1u);
    }
    void Line(const std::string& s) { body_ += std::string(indent_ * 4, ' ') + s + "\n"; }
    void Open(const std::string& s) {
        Line(s + (s.empty() ? "{" : " {"));
        indent_++;
    }
    void Close() {
        indent_--;
        Line("}");
    }

    void EmitStraight(const std::vector<Cf>& cfs);
    void EmitLoopStart(const Cf& cf);
    void EmitLoopEnd();
    void EmitDispatch(const std::vector<Cf>& cfs);
    bool EmitBranch(const Cf& cf, uint32_t index, uint32_t count);
    void EmitExec(const Cf& cf);
    void EmitAlu(const Alu& a);
    void EmitVertexFetch(const Fetch& f, uint32_t address);
    void EmitTextureFetch(const Fetch& f);
    void EmitExport(const Alu& a, bool vector, bool scalar);
    void NoteExportStream(const Alu& a);
    void EmitWrite(const std::string& dst, uint32_t swizzle, const char* src);
    void NoteWrite(uint32_t reg, bool rel, bool x);

    std::string Source(const Alu& a, int n, bool force_const);
    std::string VectorExpr(const Alu& a);
    bool FetchedSource(const Alu& a, int n) const;
    std::string CompareHook(const Alu& a);
    std::string Sampler(uint32_t t) const;
    std::string ScalarExpr(const Alu& a);
    std::string Reg(uint32_t index, bool rel) const;
    uint32_t Binding(const Fetch& f);
    uint8_t DxbcSampler(const TextureBinding& b) const;
    std::string Head() const;
    std::string Entry() const;
    std::string VertexEntry() const;

    // what an op reads and writes, for ShaderInfo::position
    struct Flow {
        std::bitset<256> reads;  // a bit per component, x of r0 first
        std::bitset<256> writes;
        bool reads_prev = false;
        bool writes_prev = false;
        bool position = false;  // exports it
        bool sure = true;       // not under a bool constant's condition
        uint32_t step = 0;      // its instruction, whose ops read before either writes
        uint64_t constants[2] = {};
    };
    Flow& NewFlow();
    void NoteSource(Flow& f, const Alu& a, int n, bool force_const, uint32_t want);
    void NoteAlu(const Alu& a, bool vector, bool scalar, uint32_t used, bool const_op);
    void NoteFetch(const Fetch& f);
    void PositionConstants();

    ShaderStage stage_;
    const uint32_t* code_;
    size_t dwords_;
    const ShaderOptions& opt_;
    ShaderInfo& info_;
    ShaderTarget target_;
    const FetchLayouts& layouts_;
    std::string body_;
    int indent_ = 0;
    bool index_written_ = false;
    bool corners_written_ = false;  // vertex: r1, where a tessellated triangle's indices arrive, written
    uint8_t fetched_[64] = {};
    uint32_t coords_kept_ = 0;
    bool weighted_ = false;
    bool hooked_ = false;
    bool exports_memory_ = false;
    bool resolve_fetches_ = false;
    bool one_fetch_ = false;        // as the glow's halving passes
    uint32_t full_stride_ = 0;      // vertex: the last full fetch's stride, which mini fetches share
    bool full_rounded_ = false;     // and its index rounding
    std::vector<Flow> flows_;
    uint32_t step_ = 0;
    bool sure_ = true;
    // vertex: straight code, so flows_ is reliable
    bool plain_ = true;
};

Translator::Flow& Translator::NewFlow() {
    Flow& f = flows_.emplace_back();
    f.sure = sure_;
    f.step = step_;
    return f;
}

// registers or constant behind the wanted components
void Translator::NoteSource(Flow& f, const Alu& a, int n, bool force_const, uint32_t want) {
    uint32_t reg = a.Reg(n);
    if (a.IsReg(n) && !force_const) {
        if (reg & 64) plain_ = false;
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t from = (Bits(a.Swizzle(n), 2 * i, 2) + i) & 3;
            if (want >> i & 1) f.reads.set((reg & 63) * 4 + from);
        }
        return;
    }
    int slot = n == 1 ? 0 : (n == 2 ? !a.IsReg(1) : !(a.IsReg(1) && a.IsReg(2)));
    if (a.ConstRel(slot)) f.constants[0] = f.constants[1] = ~0ull;
    else f.constants[reg / 128] |= 1ull << (reg / 2 % 64);
}

// an ALU instruction's vector op and scalar op, a flow each
void Translator::NoteAlu(const Alu& a, bool vector, bool scalar, uint32_t used, bool const_op) {
    uint32_t sop = a.ScalarOp();
    bool exports = a.Export();
    bool to_position = exports && a.VectorDest() == kExportPosition;
    if (a.Predicated() || (!exports && (a.VectorDestRel() || a.ScalarDestRel()))) plain_ = false;
    step_++;
    auto write = [&](Flow& f, uint32_t reg, uint32_t mask) {
        f.position = to_position && mask;
        for (uint32_t i = 0; i < 4 && !exports; i++) {
            if (mask >> i & 1) f.writes.set((reg & 63) * 4 + i);
        }
    };
    if (vector) {
        Flow& f = NewFlow();
        // up to kCndGt per component, the others read all
        uint32_t want = a.VectorOp() <= kCndGt ? a.VectorMask() : 15;
        for (uint32_t n = 1; n <= used; n++) NoteSource(f, a, int(n), false, want);
        write(f, a.VectorDest(), a.VectorMask());
    }
    if (!scalar) return;
    Flow& f = NewFlow();
    if (ScalarReadsSource(sop)) {
        // sa: the source's w; sb: x, z or a named register
        uint32_t sb = used == 3 ? 4 : 1;
        NoteSource(f, a, 3, const_op, const_op ? 8 : 8 | sb);
        uint32_t swz = a.Swizzle(3);
        uint32_t named = (sop & 1) | uint32_t(a.IsReg(3)) << 1 | (swz & 0x3C);
        if (const_op) f.reads.set(named * 4 + Bits(swz, 0, 2));
    }
    f.reads_prev = sop == kAddPrev || sop == kMulPrev || sop == kMulPrev2 || sop == kSubPrev || sop == kRetainPrev;
    f.writes_prev = sop != kRetainPrev;
    write(f, a.ScalarDest(), a.ScalarMask());
}

void Translator::NoteFetch(const Fetch& f) {
    if (f.Predicated() || f.SrcRel() || f.DstRel() || f.Op() != kVertexFetch) plain_ = false;
    step_++;
    Flow& flow = NewFlow();
    flow.reads.set((f.Src() & 63) * 4 + f.IndexComponent());
    for (uint32_t i = 0; i < 4; i++) {
        if (Bits(f.DstSwizzle(), 3 * i, 3) != 7) flow.writes.set((f.Dst() & 63) * 4 + i);
    }
}

// walks back from the exports; not plain: keeps all
void Translator::PositionConstants() {
    info_.position[0] = info_.constants[0];
    info_.position[1] = info_.constants[1];
    if (!plain_) return;
    std::bitset<256> wanted;
    bool wants_prev = false;
    uint64_t position[2] = {};
    for (size_t end = flows_.size(); end > 0;) {
        size_t first = end - 1;
        while (first > 0 && flows_[first - 1].step == flows_[first].step) first--;
        std::bitset<256> reads;
        std::bitset<256> written;
        bool reads_prev = false;
        bool written_prev = false;
        for (size_t i = first; i < end; i++) {
            const Flow& f = flows_[i];
            bool taken = f.position || (f.writes & wanted).any() || (f.writes_prev && wants_prev);
            if (!taken) continue;
            reads |= f.reads;
            reads_prev = reads_prev || f.reads_prev;
            if (f.sure) written |= f.writes;
            written_prev = written_prev || (f.sure && f.writes_prev);
            position[0] |= f.constants[0];
            position[1] |= f.constants[1];
        }
        wanted = (wanted & ~written) | reads;
        wants_prev = (wants_prev && !written_prev) || reads_prev;
        end = first;
    }
    info_.position[0] = position[0];
    info_.position[1] = position[1];
}

std::string Translator::Reg(uint32_t index, bool rel) const {
    return rel ? F("r[(%u + aL) & 63]", index) : F("r[%u]", index);
}

std::string Translator::Source(const Alu& a, int n, bool force_const) {
    uint32_t reg = a.Reg(n);
    std::string s;
    if (a.IsReg(n) && !force_const) {
        s = Reg(reg & 63, reg & 64);
        if (reg & 128) s = "abs(" + s + ")";
    } else {
        int slot = n == 1 ? 0 : (n == 2 ? !a.IsReg(1) : !(a.IsReg(1) && a.IsReg(2)));
        if (a.ConstRel(slot)) {
            s = F("c[(%u + %s) & 255]", reg, a.ConstRelToA0() ? "a0" : "aL");
            info_.constants[0] = info_.constants[1] = ~0ull;
        } else {
            s = F("c[%u]", reg);
            info_.constants[reg / 128] |= 1ull << (reg / 2 % 64);
        }
        if (a.AbsConstants()) s = "abs(" + s + ")";
    }
    std::string swizzle = ".";
    for (int i = 0; i < 4; i++) swizzle += kComp[(Bits(a.Swizzle(n), 2 * i, 2) + i) & 3];
    if (swizzle != ".xyzw") s += swizzle;
    return a.Negate(n) ? "-" + s : s;
}

std::string Translator::Sampler(uint32_t t) const {
    if (Dxbc()) return F("s%u", info_.sampler_slots[t]);
    if (!opt_.sampler_heap) return F("s%u", t);
    return F("g_samplers[g_%s_samplers[%u].%c]", Pixel() ? "ps" : "vs", (t & 31) / 4, "xyzw"[t % 4]);
}

bool Translator::FetchedSource(const Alu& a, int n) const {
    return a.IsReg(n) && !(a.Reg(n) & 0xC0) && !a.Negate(n) && fetched_[a.Reg(n) & 63];
}

bool OneComponent(const Alu& a, int n) {
    uint32_t swizzle = a.Swizzle(n);
    for (int i = 1; i < 4; i++) {
        if (((Bits(swizzle, 2 * i, 2) + i) & 3) != Bits(swizzle, 0, 2)) return false;
    }
    return true;
}

std::string Translator::CompareHook(const Alu& a) {
    uint32_t op = a.VectorOp();
    if (!Pixel() || !weighted_ || (op != kSetGt && op != kSetGte)) return {};
    bool flipped = FetchedSource(a, 1) && OneComponent(a, 2);
    if (!flipped && !(FetchedSource(a, 2) && OneComponent(a, 1))) return {};
    int fetches = flipped ? 1 : 2;
    uint32_t t = fetched_[a.Reg(fetches) & 63] - 1u;
    CompareSite site{t, opt_.tex_flags[t], Sampler(t), F("g_tc%u", t), flipped ? "s2.x" : "s1.x", flipped};
    std::string hooked = Hooks().Compare(site);
    hooked_ = hooked_ || !hooked.empty();
    return hooked;
}

std::string Translator::VectorExpr(const Alu& a) {
    switch (a.VectorOp()) {
        case kAdd: return "s1 + s2";
        case kMul: return "xmul(s1, s2)";
        case kMax: return "max(s1, s2)";
        case kMin: return "min(s1, s2)";
        case kSetE: return "float4(s1 == s2)";
        case kSetGt: return "float4(s1 > s2)";
        case kSetGte: return "float4(s1 >= s2)";
        case kSetNe: return "float4(s1 != s2)";
        case kFrac: return "frac(s1)";
        case kTrunc: return "trunc(s1)";
        case kFloor: return "floor(s1)";
        case kMulAdd: return "xmul(s1, s2) + s3";
        case kCndE: return "select(s1 == 0, s2, s3)";
        case kCndGte: return "select(s1 >= 0, s2, s3)";
        case kCndGt: return "select(s1 > 0, s2, s3)";
        case kDot4: return "xdot4(s1, s2).xxxx";
        case kDot3: return "xdot3(s1, s2).xxxx";
        case kDot2Add: return "(xdot2(s1, s2) + s3.x).xxxx";
        case kCube: return "Cube(s1)";
        case kMax4: return "max(max(s1.x, s1.y), max(s1.z, s1.w)).xxxx";
        case kPredSetEPush: return "PredPush(s1.w == 0 && s2.w == 0, s1.x == 0 && s2.x == 0, s1)";
        case kPredSetNePush: return "PredPush(s1.w == 0 && s2.w != 0, s1.x == 0 && s2.x != 0, s1)";
        case kPredSetGtPush: return "PredPush(s1.w == 0 && s2.w > 0, s1.x == 0 && s2.x > 0, s1)";
        case kPredSetGtePush: return "PredPush(s1.w == 0 && s2.w >= 0, s1.x == 0 && s2.x >= 0, s1)";
        case kKillE: return "Kill(any(s1 == s2))";
        case kKillGt: return "Kill(any(s1 > s2))";
        case kKillGte: return "Kill(any(s1 >= s2))";
        case kKillNe: return "Kill(any(s1 != s2))";
        case kDst: return "float4(1, xmul(s1.y, s2.y), s1.z, s2.w)";
        case kMaxA: return "MaxA(s1, s2)";
        default:
            info_.unknown++;
            return "(float4)0";
    }
}

// sa, sb: the source's w and x slots, or z
std::string Translator::ScalarExpr(const Alu& a) {
    switch (a.ScalarOp()) {
        case kAddS: return "sa + sb";
        case kAddPrev: return "sa + ps";
        case kMulS: return "xmul(sa, sb)";
        case kMulPrev: return "xmul(sa, ps)";
        case kMulPrev2: return "MulPrev2(sa, sb)";
        case kMaxS: return "max(sa, sb)";
        case kMinS: return "min(sa, sb)";
        case kSetES: return "float(sa == 0)";
        case kSetGtS: return "float(sa > 0)";
        case kSetGteS: return "float(sa >= 0)";
        case kSetNeS: return "float(sa != 0)";
        case kFracS: return "frac(sa)";
        case kTruncS: return "trunc(sa)";
        case kFloorS: return "floor(sa)";
        case kExpIeee: return "exp2(sa)";
        case kLogClamp: return "max(log2(sa), -kFltMax)";
        case kLogIeee: return "log2(sa)";
        case kRecipClamp: return "clamp(1 / sa, -kFltMax, kFltMax)";
        case kRecipFf: return "Ff(1 / sa)";
        case kRecipIeee: return "1 / sa";
        case kRecipSqClamp: return "clamp(rsqrt(sa), -kFltMax, kFltMax)";
        case kRecipSqFf: return "Ff(rsqrt(sa))";
        case kRecipSqIeee: return "rsqrt(sa)";
        case kMaxAS: return "MaxAS(sa, sb, false)";
        case kMaxAFloorS: return "MaxAS(sa, sb, true)";
        case kSubS: return "sa - sb";
        case kSubPrev: return "sa - ps";
        case kPredSetE: return "PredSet(sa == 0)";
        case kPredSetNe: return "PredSet(sa != 0)";
        case kPredSetGt: return "PredSet(sa > 0)";
        case kPredSetGte: return "PredSet(sa >= 0)";
        case kPredSetInv: return "PredSetInv(sa)";
        case kPredSetPop: return "PredSetPop(sa)";
        case kPredSetClr: return "PredSetClr()";
        case kPredSetRestore: return "PredSetRestore(sa)";
        case kKillES: return "Kill(sa == 0)";
        case kKillGtS: return "Kill(sa > 0)";
        case kKillGteS: return "Kill(sa >= 0)";
        case kKillNeS: return "Kill(sa != 0)";
        case kKillOne: return "Kill(sa == 1)";
        case kSqrtIeee: return "sqrt(sa)";
        case kMulConst0:
        case kMulConst1: return "xmul(sa, sb)";
        case kAddConst0:
        case kAddConst1: return "sa + sb";
        case kSubConst0:
        case kSubConst1: return "sa - sb";
        case kSin: return "sin(sa)";
        case kCos: return "cos(sa)";
        case kRetainPrev: return "ps";
        default:
            info_.unknown++;
            return "0";
    }
}

// both ops read registers before either writes
void Translator::EmitAlu(const Alu& a) {
    Open(a.Predicated() ? (a.PredCondition() ? "if (p)" : "if (!p)") : "");
    uint32_t vop = a.VectorOp();
    uint32_t sop = a.ScalarOp();
    bool vector = a.VectorMask() || (vop >= kPredSetEPush && vop <= kKillNe) || vop == kMaxA;
    bool scalar = sop != kRetainPrev || a.ScalarMask();
    uint32_t used = vector ? VectorOperands(vop) : 0;
    bool const_op = ScalarConstOp(sop);
    if (!Pixel()) NoteAlu(a, vector, scalar, used, const_op);
    for (int n = 1; n <= 3; n++) {
        bool scalar_reads = n == 3 && scalar && ScalarReadsSource(sop);
        if (uint32_t(n) <= used || scalar_reads) {
            Line(F("float4 s%d = %s;", n, Source(a, n, n == 3 && const_op).c_str()));
        }
    }
    if (scalar && ScalarReadsSource(sop)) {
        Line("float sa = s3.w;");
        if (const_op) {
            // register number hides in the opcode's low bit
            uint32_t swz = a.Swizzle(3);
            uint32_t reg = (sop & 1) | uint32_t(a.IsReg(3)) << 1 | (swz & 0x3C);
            std::string sb = F("r[%u].%c", reg, kComp[Bits(swz, 0, 2)]);
            if (a.AbsConstants()) sb = "abs(" + sb + ")";
            if (a.Negate(3)) sb = "-" + sb;
            Line("float sb = " + sb + ";");
        } else {
            Line(used == 3 ? "float sb = s3.z;" : "float sb = s3.x;");
        }
    }
    if (vector) {
        std::string compare = CompareHook(a);
        Line(F("float4 vt = %s;", compare.empty() ? VectorExpr(a).c_str() : compare.c_str()));
        if (a.VectorClamp()) Line("vt = saturate(vt);");
    }
    if (scalar) {
        Line(F("float st = %s;", ScalarExpr(a).c_str()));
        if (a.ScalarClamp()) Line("st = saturate(st);");
    }
    if (a.Export()) {
        EmitExport(a, vector, scalar);
    } else {
        static const char* kMasks[16] = {"",   "x",   "y",   "xy",   "z",   "xz",   "yz",   "xyz",
                                         "w",  "xw",  "yw",  "xyw",  "zw",  "xzw",  "yzw",  "xyzw"};
        if (a.VectorMask() && !a.VectorDestRel()) fetched_[a.VectorDest() & 63] = 0;
        if (a.ScalarMask() && !a.ScalarDestRel()) fetched_[a.ScalarDest() & 63] = 0;
        if (a.VectorMask()) {
            const char* m = kMasks[a.VectorMask()];
            Line(F("%s.%s = vt.%s;", Reg(a.VectorDest(), a.VectorDestRel()).c_str(), m, m));
            NoteWrite(a.VectorDest(), a.VectorDestRel(), a.VectorMask() & 1);
        }
        if (a.ScalarMask()) {
            Line(F("%s.%s = st;", Reg(a.ScalarDest(), a.ScalarDestRel()).c_str(), kMasks[a.ScalarMask()]));
            NoteWrite(a.ScalarDest(), a.ScalarDestRel(), a.ScalarMask() & 1);
        }
    }
    if (scalar && sop != kRetainPrev) Line("ps = st;");
    Line("CommitAlu();");
    Close();
}

// vector result where its mask is set, scalar where its is
void Translator::EmitExport(const Alu& a, bool vector, bool scalar) {
    uint32_t d = a.VectorDest();
    std::string target;
    if (!Pixel() && d == kExportPosition) {
        target = "o_pos";
    } else if (!Pixel() && d == kExportPointSize) {
        target = "o_pts";
        info_.writes_point_size = true;
    } else if (!Pixel() && d < kInterpolators) {
        target = F("o[%u]", d);
        info_.exports |= 1u << d;
    } else if (Pixel() && d < kColorTargets) {
        target = F("oC[%u]", d);
        info_.exports |= 1u << d;
    } else if (Pixel() && d == kExportDepth) {
        info_.writes_depth = true;
        if (a.VectorMask() & 1) Line(a.ScalarMask() & 1 ? "oDepth = 1;" : "oDepth = vt.x;");
        else if (a.ScalarMask() & 1) Line("oDepth = st;");
        return;
    } else if (d == kExportAddress) {
        exports_memory_ = true;
        target = "g_export_at";
        NoteExportStream(a);
    } else if (d >= kExportData && d < kExportData + kExportDataCount) {
        target = F("g_export_data[%u]", d - kExportData);
    } else {
        return;
    }
    uint32_t vm = vector ? a.VectorMask() : 0;
    uint32_t sm = scalar ? a.ScalarMask() : 0;
    uint32_t zero = a.ScalarDestRel() ? ~(a.VectorMask() | a.ScalarMask()) : 0;
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t bit = 1u << i;
        if (zero & bit) Line(F("%s.%c = 0;", target.c_str(), kComp[i]));
        else if (vm & sm & bit) Line(F("%s.%c = 1;", target.c_str(), kComp[i]));
        else if (vm & bit) Line(F("%s.%c = vt.%c;", target.c_str(), kComp[i], kComp[i]));
        else if (sm & bit) Line(F("%s.%c = st;", target.c_str(), kComp[i]));
    }
    if (d >= kExportData && d < kExportData + kExportDataCount) Line(F("Export(%u);", d - kExportData));
}

// the title writes the address as an index plus its stream's constant
void Translator::NoteExportStream(const Alu& a) {
    if (a.VectorOp() != kMulAdd || a.IsReg(3)) return;
    int slot = !(a.IsReg(1) && a.IsReg(2));
    if (!a.ConstRel(slot) && info_.export_stream < 0) info_.export_stream = int16_t(a.Reg(3));
}

// 0-3 component, 4 and 6 zero, 5 one, 7 keeps
void Translator::EmitWrite(const std::string& dst, uint32_t swizzle, const char* src) {
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t s = Bits(swizzle, 3 * i, 3);
        if (s < 4) Line(F("%s.%c = %s.%c;", dst.c_str(), kComp[i], src, kComp[s]));
        else if (s != 7) Line(F("%s.%c = %u;", dst.c_str(), kComp[i], s == 5 ? 1u : 0u));
    }
}

// r0.x holds the vertex index until written
void Translator::NoteWrite(uint32_t reg, bool rel, bool x) {
    if (rel || (reg == 0 && x)) index_written_ = true;
    if (rel || reg == 1) corners_written_ = true;
}

void Translator::EmitVertexFetch(const Fetch& f, uint32_t address) {
    if (Pixel()) {
        info_.unknown++;
        return;
    }
    bool own_index = f.Src() == 0 && !f.SrcRel() && f.IndexComponent() == 0 && !index_written_;
    if (!own_index) info_.fetch_anywhere = true;
    if (f.Src() == 1 && !f.SrcRel() && !corners_written_) info_.control_points = true;
    uint32_t k = uint32_t(info_.fetches.size());
    if (!f.VertexMini()) full_stride_ = f.VertexStride();
    if (!f.VertexMini()) full_rounded_ = f.IndexRounded();
    info_.fetches.push_back({uint16_t(address), uint8_t(f.VertexConst()), uint8_t(f.Dst()), !own_index, f.VertexOffset(),
                             full_stride_, f.VertexFormat()});
    NoteFetch(f);
    Open(f.Predicated() ? (f.PredCondition() ? "if (p)" : "if (!p)") : "");
    std::string index = Reg(f.Src(), f.SrcRel()) + "." + kComp[f.IndexComponent()];
    // an index the shader worked out may hold a fraction
    if (!own_index && !full_rounded_) index = "floor(" + index + ")";
    std::string layout = k < layouts_.size() ? F(", 0x%X, 0x%X", layouts_[k].format, layouts_[k].swizzle) : "";
    Line(F("float4 fv = VertexFetch(%u, %s%s);", k, index.c_str(), layout.c_str()));
    EmitWrite(Reg(f.Dst(), f.DstRel()), f.DstSwizzle(), "fv");
    NoteWrite(f.Dst(), f.DstRel(), Bits(f.DstSwizzle(), 0, 3) != 7);
    Close();
}

uint32_t Translator::Binding(const Fetch& f) {
    TextureBinding b;
    b.fetch = uint8_t(f.TextureConst());
    b.dimension = uint8_t(f.Dimension());
    b.mag = uint8_t(f.MagFilter());
    b.min = uint8_t(f.MinFilter());
    b.mip = uint8_t(f.MipFilter());
    b.aniso = uint8_t(f.Aniso());
    auto& list = info_.textures;
    for (uint32_t i = 0; i < list.size(); i++) {
        const TextureBinding& o = list[i];
        bool same = o.fetch == b.fetch && o.dimension == b.dimension && o.mag == b.mag && o.min == b.min &&
                    o.mip == b.mip && o.aniso == b.aniso;
        if (!same) continue;
        if (i < 32) info_.taps |= 1u << i;
        return i;
    }
    list.push_back(b);
    if (Dxbc()) info_.sampler_slots.push_back(DxbcSampler(b));
    return uint32_t(list.size() - 1);
}

uint8_t Translator::DxbcSampler(const TextureBinding& b) const {
    uint32_t i = uint32_t(info_.sampler_slots.size());
    if (i < kDxbcSamplers) return uint8_t(i);
    for (uint32_t k = 0; k < kDxbcSamplers; k++) {
        if (info_.textures[k].fetch == b.fetch) return uint8_t(k);
    }
    return uint8_t(kDxbcSamplers - 1);
}

void Translator::EmitTextureFetch(const Fetch& f) {
    if (!Pixel()) NoteFetch(f);
    uint32_t op = f.Op();
    NoteWrite(f.Dst(), f.DstRel(), Bits(f.DstSwizzle(), 0, 3) != 7);
    std::string src = Reg(f.Src(), f.SrcRel());
    std::string coord = F("%s.%c%c%c", src.c_str(), kComp[f.CoordComponent(0)], kComp[f.CoordComponent(1)],
                          kComp[f.CoordComponent(2)]);
    Open(f.Predicated() ? (f.PredCondition() ? "if (p)" : "if (!p)") : "");
    Line("float3 tc = " + coord + ";");
    if (op == kSetTexLod) {
        Line("lod = tc.x;");
    } else if (op == kSetGradientsH || op == kSetGradientsV) {
        Line(F("grad_%c = float4(tc, 0);", op == kSetGradientsH ? 'h' : 'v'));
    } else if (op == kGetBorderColorFrac) {
        Line("float4 ft = 0;");
        EmitWrite(Reg(f.Dst(), f.DstRel()), f.DstSwizzle(), "ft");
    } else if (op == kTextureFetch || op == kGetWeights || op == kGetCompTexLod || op == kGetGradients) {
        uint32_t t = Binding(f);
        uint32_t dim = f.Dimension();
        bool cube = dim == kDimCube;
        bool deep = dim == kDim2D && opt_.deep[t & 31];
        bool volume = (dim == kDim3D && !opt_.flat[t & 31]) || deep;
        const char* uvt = volume ? "float3" : "float2";
        if (volume) Line(F("float3 size; t%u.GetDimensions(size.x, size.y, size.z);", t));
        else Line(F("float2 size; t%u.GetDimensions(size.x, size.y);", t));
        if (cube) Line("float2 uv = tc.xy;");
        else if (dim == kDim1D) Line("float2 uv = float2(tc.x, 0.5);");
        else Line(F("%s uv = tc.%s;", uvt, volume ? "xyz" : "xy"));
        int32_t ox = f.Offset(0);
        int32_t oy = f.Offset(1);
        int32_t oz = f.Offset(2);
        // resolves hold s host texels per title texel
        bool planar = (dim == kDim2D && !deep) || (dim == kDim3D && opt_.flat[t & 31]);
        if (Pixel() && planar && t < 32) {
            resolve_fetches_ = true;
            Line(F("float h = (g_resolved_ps >> %u & 1) ? g_resolve_shift : 0;", t));
            Line("float q = h * g_resolve_centred;");
            if (f.Unnormalized()) Line("uv *= (2 * h + 1) / size;");
            if (ox || oy) Line(F("uv += float2(%d, %d) * 0.5 * (2 * h + 1) / size;", ox, oy));
            // title texel fractions, at the fetch's own point
            if (op != kGetWeights) {
                std::string point = F("PointTexel(uv, size, 2 * h + 1, q, g_depth_ps >> %u & 1)", t);
                Line(F("uv = (g_point_ps >> %u & 1) ? %s : uv - (h - q) / size;", t, point.c_str()));
            }
            if (one_fetch_) Line("float2 dx = ddx_fine(uv), dy = ddy_fine(uv);");
            Line(F("uv = TitleTexel(uv, size, g_resolved_ps >> %u & 1, g_copies_ps >> %u & 1);", t, t));
        } else {
            if (f.Unnormalized() && !cube) Line("uv /= size;");
            if (!cube && (ox || oy || oz)) {
                Line(volume ? F("uv += float3(%d, %d, %d) * 0.5 / size;", ox, oy, oz)
                            : F("uv += float2(%d, %d) * 0.5 / size;", ox, oy));
            }
        }
        std::string at = cube ? "CubeDir(tc)" : "uv";
        std::string smp = Sampler(t);
        std::string fetch;
        bool title_texels = Pixel() && planar && t < 32;
        if (op == kGetWeights && title_texels) {
            fetch = "float4(frac(uv * size / (2 * h + 1) - 0.5), 0, 0)";
        } else if (op == kGetWeights) {
            fetch = cube ? "float4(frac((tc.xy - 1) * size - 0.5), 0, 0)"
                         : (volume ? "float4(frac(uv * size - 0.5), 0)" : "float4(frac(uv * size - 0.5), 0, 0)");
        } else if (op == kGetCompTexLod) {
            fetch = Pixel() ? F("float4(t%u.CalculateLevelOfDetail(%s, %s), 0, 0, 0)", t, smp.c_str(), at.c_str())
                            : "(float4)0";
        } else if (op == kGetGradients) {
            // x's then y's, per title pixel
            const char* grad =
                Barycentric() ? "Gradients(tc.xy)" : "float4(ddx(tc.x), ddy(tc.x), ddx(tc.y), ddy(tc.y))";
            fetch = Pixel() ? F("%s / g_vpos_scale", grad) : "(float4)0";
        } else if (f.RegisterGradients()) {
            const char* g = cube || volume ? "xyz" : "xy";
            fetch = F("t%u.SampleGrad(%s, %s, grad_h.%s, grad_v.%s)", t, smp.c_str(), at.c_str(), g, g);
        } else if (f.RegisterLod() || !Pixel()) {
            const char* lod = f.RegisterLod() ? "lod + " : "";
            fetch = F("t%u.SampleLevel(%s, %s, %s%g)", t, smp.c_str(), at.c_str(), lod, f.LodBias());
        } else if (f.LodBias() != 0) {
            fetch = F("t%u.SampleBias(%s, %s, %g)", t, smp.c_str(), at.c_str(), f.LodBias());
        } else {
            fetch = F("t%u.Sample(%s, %s)", t, smp.c_str(), at.c_str());
        }
        bool wide = kWideTaps && Pixel() && planar && t < 32 && op == kTextureFetch && !f.RegisterGradients() && !f.RegisterLod();
        if (wide) {
            // a branch: a ternary would run both
            Line("float4 ft;");
            Line(F("[branch] if (g_wide_ps >> %u & 1) ft = WideTap(t%u, %s, uv, size, g_blur_ps >> %u & 1);", t, t,
                   smp.c_str(), t));
            Line("else ft = " + fetch + ";");
        } else if (one_fetch_ && title_texels && op == kTextureFetch && !f.RegisterGradients() && !f.RegisterLod()) {
            Line("float4 ft;");
            Line(F("[branch] if (g_vpos_scale < 1 && (g_resolved_ps & g_copies_ps & ~g_point_ps) >> %u & 1)", t));
            Line(F("    ft = ShrunkTexel(t%u, %s, uv, size, dx, dy);", t, smp.c_str()));
            Line("else ft = " + fetch + ";");
        } else {
            Line("float4 ft = " + fetch + ";");
        }
        if (Dxbc() && op == kTextureFetch) Line(F("ft = Swizzled(ft, %u);", t));
        if (op == kTextureFetch && t < 32) {
            static const char kC[] = "xyzw";
            Line(F("uint fx = %s[%u].%c >> %u & 0xffff;", Pixel() ? "g_ps_exp" : "g_vs_exp", t >> 3, kC[(t >> 1) & 3],
                   (t & 1) * 16));
            if (g_gamma_textures) Line("[branch] if (fx >> 12) ft = Linear(ft, fx >> 12);");
            Line("ft *= ExpScale(fx);");
        }
        bool flagged = Pixel() && planar && !f.Unnormalized() && t < 32 && opt_.tex_flags[t];
        weighted_ = weighted_ || (flagged && op == kGetWeights);
        if (!f.DstRel()) fetched_[f.Dst() & 63] = flagged && op == kTextureFetch ? uint8_t(t + 1) : 0;
        if (flagged && op == kTextureFetch) {
            Line(F("g_tc%u = tc;", t));
            coords_kept_ |= 1u << t;
        }
        std::string fetched = op == kTextureFetch ? Hooks().Fetched(t, opt_.tex_flags[t & 31]) : std::string();
        if (!fetched.empty()) Line(fetched);
        EmitWrite(Reg(f.Dst(), f.DstRel()), f.DstSwizzle(), "ft");
    } else {
        info_.unknown++;
    }
    Close();
}

void Translator::EmitExec(const Cf& cf) {
    uint32_t op = cf.Op();
    if (op == kCfCondExec || op == kCfCondExecEnd || op == kCfCondExecPredClean || op == kCfCondExecPredCleanEnd) {
        sure_ = false;
        Open(F("if (BoolConst(%u) == %s)", cf.BoolIndex(), cf.Condition() ? "true" : "false"));
    } else if (op == kCfCondPredExec || op == kCfCondPredExecEnd) {
        plain_ = false;
        Open(cf.Condition() ? "if (p)" : "if (!p)");
    } else {
        Open("");
    }
    for (uint32_t k = 0; k < cf.Count(); k++) {
        uint32_t at = cf.Address() + k;
        if (size_t(at) * 3 + 3 > dwords_) {
            info_.unknown++;
            break;
        }
        const uint32_t* w = code_ + at * 3;
        if (cf.Serialize() >> (2 * k) & 1) {
            Fetch f{w[0], w[1], w[2]};
            if (f.Op() == kVertexFetch) EmitVertexFetch(f, at);
            else EmitTextureFetch(f);
        } else {
            EmitAlu(Alu{w[0], w[1], w[2]});
        }
    }
    sure_ = true;
    Close();
}

bool FetchesOnce(const std::vector<Cf>& cfs, const uint32_t* code, size_t dwords) {
    uint32_t fetches = 0;
    for (const Cf& cf : cfs) {
        for (uint32_t k = 0; cf.IsExec() && k < cf.Count(); k++) {
            size_t at = size_t(cf.Address() + k) * 3;
            if (at + 3 > dwords || !(cf.Serialize() >> (2 * k) & 1)) continue;
            Fetch f{code[at], code[at + 1], code[at + 2]};
            fetches += f.Op() == kTextureFetch;
        }
    }
    return fetches == 1;
}

// no jumps or calls, loops closed by their own end
bool Structured(const std::vector<Cf>& cfs) {
    std::vector<uint32_t> open;
    for (uint32_t i = 0; i < cfs.size(); i++) {
        const Cf& cf = cfs[i];
        if (cf.IsExec() && cf.EndsShader()) return open.empty();
        if (!cf.Branches()) continue;
        if (cf.Op() == kCfLoopStart) {
            open.push_back(i);
            continue;
        }
        if (cf.Op() != kCfLoopEnd || open.empty()) return false;
        const Cf& start = cfs[open.back()];
        if (cf.Target() != open.back() + 1 || start.Target() != i + 1 || start.LoopId() != cf.LoopId()) return false;
        open.pop_back();
    }
    return open.empty();
}

void Translator::EmitLoopStart(const Cf& cf) {
    Open("");
    Line(F("uint lc = LoopConst(%u);", cf.LoopId()));
    Line("int outer = aL;");
    Line("aL = int((lc >> 8) & 255);");
    Open("[loop] for (uint n = 0; n < (lc & 255); n++)");
}

void Translator::EmitLoopEnd() {
    Line("aL += int(lc << 8) >> 24;");
    Close();
    Line("aL = outer;");
    Close();
}

// real loops: FXC broke them through EmitDispatch
void Translator::EmitStraight(const std::vector<Cf>& cfs) {
    for (const Cf& cf : cfs) {
        if (cf.Op() == kCfLoopStart) EmitLoopStart(cf);
        if (cf.Op() == kCfLoopEnd) EmitLoopEnd();
        if (!cf.IsExec()) continue;
        EmitExec(cf);
        if (cf.EndsShader()) return;
    }
}

bool Translator::EmitBranch(const Cf& cf, uint32_t index, uint32_t count) {
    std::string cond = cf.OnPredicate() ? (cf.Condition() ? "p" : "!p")
                                        : F("BoolConst(%u) == %s", cf.BoolIndex(), cf.Condition() ? "true" : "false");
    auto jump = [&](const std::string& taken, uint32_t target) {
        if (index + 1 < count) {
            Line(F("pc = (%s) ? %u : %u;", taken.c_str(), target, index + 1));
        } else {
            Line(F("if (!(%s)) return;", taken.c_str()));
            Line(F("pc = %u;", target));
        }
    };
    switch (cf.Op()) {
        case kCfCondJmp:
            if (cf.Unconditional()) {
                Line(F("pc = %u;", cf.Target()));
                return true;
            }
            jump(cond, cf.Target());
            return true;
        case kCfCondCall: {
            std::string taken = cf.Unconditional() ? "true" : cond;
            Line(F("if (%s) { calls[sp & 3] = %u; sp++; }", taken.c_str(), index + 1));
            jump(taken, cf.Target());
            return true;
        }
        case kCfReturn:
            Line("if (sp == 0) return;");
            Line("sp--;");
            Line("pc = calls[sp & 3];");
            return true;
        case kCfLoopStart:
            Open("");
            Line(F("uint lc = LoopConst(%u);", cf.LoopId()));
            Line("loop_al[lp & 3] = aL;");
            Line("loop_n[lp & 3] = lc & 255;");
            Line("lp++;");
            Line("aL = int((lc >> 8) & 255);");
            Line("bool skip = (lc & 255) == 0;");
            Line("if (skip) { lp--; aL = loop_al[lp & 3]; }");
            jump("skip", cf.Target());
            Close();
            return true;
        case kCfLoopEnd:
            Open("");
            Line("uint top = (lp - 1) & 3;");
            Line(F("aL += int(LoopConst(%u) << 8) >> 24;", cf.LoopId()));
            Line("loop_n[top]--;");
            Line("bool again = loop_n[top] > 0;");
            Line("if (!again) { aL = loop_al[top]; lp--; }");
            jump("again", cf.Target());
            Close();
            return true;
    }
    return false;
}

// an if per entry point, pc picks the next
void Translator::EmitDispatch(const std::vector<Cf>& cfs) {
    std::vector<uint32_t> labels = {0};
    for (uint32_t i = 0; i < cfs.size(); i++) {
        const Cf& cf = cfs[i];
        if (cf.Branches()) {
            labels.push_back(cf.Target());
            labels.push_back(i + 1);
        }
    }
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    labels.erase(std::remove_if(labels.begin(), labels.end(), [&](uint32_t l) { return l >= cfs.size(); }),
                 labels.end());

    Line("uint pc = 0;");
    Line("uint calls[4] = {0, 0, 0, 0};");
    Line("uint sp = 0;");
    Line("int loop_al[4] = {0, 0, 0, 0};");
    Line("uint loop_n[4] = {0, 0, 0, 0};");
    Line("uint lp = 0;");
    bool looped = false;
    for (uint32_t i = 0; i < cfs.size(); i++) {
        bool forward = cfs[i].Op() == kCfCondJmp && cfs[i].Target() > i;
        looped = looped || (cfs[i].Branches() && !forward);
    }
    if (looped) Open("[loop] for (;;)");
    for (size_t l = 0; l < labels.size(); l++) {
        uint32_t end = l + 1 < labels.size() ? labels[l + 1] : uint32_t(cfs.size());
        Open(F("%sif (pc == %u)", l && looped ? "else " : "", labels[l]));
        bool done = false;
        for (uint32_t i = labels[l]; i < end && !done; i++) {
            const Cf& cf = cfs[i];
            if (cf.IsExec()) {
                EmitExec(cf);
                if (cf.EndsShader()) {
                    Line("return;");
                    done = true;
                }
            } else if (cf.Branches()) {
                done = EmitBranch(cf, i, uint32_t(cfs.size()));
            }
        }
        if (!done) Line(end < cfs.size() ? F("pc = %u;", end) : "return;");
        Close();
    }
    if (!looped) return;
    Line("else return;");
    Close();
}

std::string Translator::Head() const {
    std::string s = Dxbc() ? kDxbcPrelude : "";
    s += kPrelude + Hooks().Constants() + kPreludeEnd;
    if (Spirv() && Pixel()) {
        size_t multiply = s.find("float xmul(");
        s.replace(multiply, s.find("float xdot4(") - multiply, kKnownMultiply);
    }
    std::string stage = Pixel() ? kPixelPrelude : kVertexPrelude;
    if (!Pixel()) stage += std::string(layouts_.empty() ? kAnyLayout : kKnownLayout) + kVertexFetchBody;
    // DXBC has no register spaces
    if (Dxbc() && !Pixel()) stage.replace(stage.find("t0, space1"), 10, F("t%u", kDxbcVertexSlot));
    if (Spirv() && !Pixel()) stage.replace(stage.find("t0, space1"), 10, "t0");
    if (Spirv() && Pixel()) s.replace(s.find("register(b0)"), 12, F("register(b%u)", kSpirvPixelFloats));
    s += stage;
    if (exports_memory_) {
        std::string exports = info_.memexport ? kExportPrelude : kNoExportPrelude;
        if (Dxbc() && info_.memexport) exports.replace(exports.find("u0, space3"), 10, F("u%u", kDxbcExportSlot));
        s += exports;
    }
    s += R"(static bool pn;
static bool pn_set;
static int a0n;
static bool a0n_set;

// the predicate tests w, the result x: src1 w must be 0 and src2 w passes the compare
float4 PredPush(bool c, bool zero, float4 s1) { pn = c; pn_set = true; return zero ? (float4)0 : (s1.x + 1).xxxx; }
float PredSet(bool c) { pn = c; pn_set = true; return c ? 0 : 1; }
float PredSetInv(float a) { pn = a == 1; pn_set = true; return pn ? 0 : (a == 0 ? 1 : a); }
float PredSetPop(float a) { float v = a - 1; pn = v <= 0; pn_set = true; return pn ? 0 : v; }
float PredSetClr() { pn = false; pn_set = true; return kFltMax; }
float PredSetRestore(float a) { pn = a == 0; pn_set = true; return pn ? 0 : a; }
float4 MaxA(float4 s1, float4 s2) { a0n = AddressReg(s1.w); a0n_set = true; return max(s1, s2); }
float MaxAS(float a, float b, bool floor_only) {
    a0n = floor_only ? clamp(int(floor(a)), -256, 255) : AddressReg(a);
    a0n_set = true;
    return max(a, b);
}
float Ff(float v) { return isinf(v) ? 0 : v; }
float MulPrev2(float a, float b) {
    bool bad = ps == -kFltMax || isinf(ps) || isnan(ps) || isinf(b) || isnan(b) || b <= 0;
    return bad ? -kFltMax : xmul(a, ps);
}
void CommitAlu() {
    if (pn_set) p = pn;
    if (a0n_set) a0 = a0n;
    pn_set = false;
    a0n_set = false;
}
)";
    s += Pixel() ? "float Kill(bool c) { if (c) discard; return c ? 1 : 0; }\n"
                 : "float Kill(bool c) { return c ? 1 : 0; }\n";
    if (opt_.motion && !Pixel()) {
        std::string motion = kMotionPrelude;
        // SPIR-V: the pixel floats in b6, motion in b4 and b5
        if (Spirv()) {
            motion.replace(motion.find("register(b5)"), 12, "register(b4)");
            motion.replace(motion.find("register(b6)"), 12, "register(b5)");
        }
        s += motion;
    }
    if (opt_.sampler_heap) s += F("SamplerState g_samplers[%u] : register(s0, space1);\n", kSamplerHeapSlots);
    for (uint32_t i = 0; i < 32; i++) {
        if (coords_kept_ >> i & 1) s += F("static float3 g_tc%u;\n", i);
    }
    if (hooked_ || resolve_fetches_) s += "static float2 g_pixel;\n";
    if (hooked_) s += Hooks().Helpers();
    if (resolve_fetches_) s += std::string(kPointTexel) + kTitleTexel + (kWideTaps ? kWideTap : "");
    if (resolve_fetches_ && one_fetch_) s += kShrunkTexel;
    if (!info_.textures.empty() && g_gamma_textures) s += kLinear;
    if (Barycentric()) s += kGradients;
    for (uint32_t i = 0; i < info_.textures.size(); i++) {
        static const char* kTypes[4] = {"Texture2D", "Texture2D", "Texture3D", "TextureCube"};
        uint32_t dim = info_.textures[i].dimension & 3;
        if (opt_.flat[i & 31]) dim = kDim2D;
        if (opt_.deep[i & 31]) dim = kDim3D;
        s += F("%s<float4> t%u : register(%s);\n", kTypes[dim], i, Slot('t', i).c_str());
        bool slot_owner = !Dxbc() || info_.sampler_slots[i] == i;
        if (!opt_.sampler_heap && slot_owner) s += F("SamplerState s%u : register(%s);\n", i, Slot('s', i).c_str());
    }
    return s;
}

// VTX_W0_FMT fixups
const char* kTitleClip = R"(    // VTX_W0_FMT clear: w is given as 1/w
    if (!(g_vtx_fmt & 4)) pos.w = 1 / pos.w;
    if ((g_vtx_fmt & 1) && (pos.w == 0 || !isfinite(pos.w))) pos.w = 1;
    // xy and z given already divided by w go back to clip space so the host's divide returns them
    if (g_vtx_fmt & 1) pos.xy *= pos.w;
    if (g_vtx_fmt & 2) pos.z *= pos.w;
)";

// weights come in r0 zyx
const char* kPatchInput = R"(void PatchInput(uint id) {
    uint4 corners = g_vfetch[kPatchFetch];
    uint segments = max(corners.w, 1);
    uint second = id & 31;
    uint third = id >> 5 & 31;
    r[0] = float4(float3(third, second, segments - second - third) / segments, 0);
    r[1] = float4(g_vertices.Load3(corners.x + (id >> 10) * corners.y), 0);
}
)";
static_assert(kPatchStepBits == 5 && kPatchShift == 10);

const char* kMotionOut = R"(    v.cur = HostClip(title);
    v.prev = g_prev == 2 ? HostClip(mul(title, g_reproject)) : 0;
    if (g_prev == 3) v.prev = v.cur;
    // the run over last frame's constants overwrites every register, so it goes last
    if (g_prev == 1) {
        Restart(float(int(id) + g_base_vertex));
        RunPrev();
        v.prev = HostClip(TitleClip(o_pos));
    }
)";

// last frame's uv: off screen when behind the camera
const char* kMotionPixel = R"(    float2 mv = (i.prev.xy / i.prev.w - i.cur.xy / i.cur.w) * float2(0.5, -0.5);
    o.motion = float4(i.prev.w > 0 ? clamp(mv, -2, 2) : 2, 0, oC[0].w >= 0.5);
    if (i.prev.w == 0) o.motion.xy = 32768;
)";

std::string Translator::VertexEntry() const {
    bool motion = opt_.motion;
    std::string title_clip = Hooks().Position() + kTitleClip;
    std::string s = R"(
struct VOut {
    float4 pos : SV_Position;
    float4 o[16] : TEXCOORD0;
    float2 sprite : TEXCOORD16;
)";
    if (motion) s += "    float4 cur : TEXCOORD17;\n    float4 prev : TEXCOORD18;\n";
    s += R"(    float4 clip0 : SV_ClipDistance0;
    float2 clip1 : SV_ClipDistance1;
};

// a point's quad corners, two triangles of one winding
static const float2 kCorners[6] = {float2(-1, 1), float2(1, 1), float2(-1, -1),
                                    float2(-1, -1), float2(1, 1), float2(1, -1)};
)";
    if (motion) s += "\nfloat4 TitleClip(float4 pos) {\n" + title_clip + "    return pos;\n}\n";
    if (info_.control_points) {
        s += F("\nstatic const uint kPatchFetch = %zu;\n", info_.fetches.size() - 1) + kPatchInput;
    }
    s += R"(
VOut main(uint id : SV_VertexID) {
    // a point's index carries its corner in the low 3 bits
    uint corner = g_points ? id & 7 : 0;
    if (g_points) id >>= 3;
)";
    s += info_.control_points ? "    PatchInput(id);\n"
                              : "    // SV_VertexID leaves out the draw's base vertex\n"
                                "    r[0].x = float(int(id) + g_base_vertex);\n";
    s += "    Run();\n";
    s += motion ? "    float4 pos = TitleClip(o_pos);\n" : "    float4 pos = o_pos;\n" + title_clip;
    s += R"(    VOut v;
    v.clip0 = float4(dot(pos, g_clip[0]), dot(pos, g_clip[1]), dot(pos, g_clip[2]), dot(pos, g_clip[3]));
    v.clip1 = float2(dot(pos, g_clip[4]), dot(pos, g_clip[5]));
)";
    if (motion) s += "    float4 title = pos;\n";
    s += R"(    pos.xyz = pos.xyz * g_ndc_scale.xyz + g_ndc_offset.xyz * pos.w;
    // the console fills whole pixels from an edge through their centres: a screen vertex there moves half a title
    // pixel up and left, onto their edge
    if (g_snap_centres && pos.w == 1) {
        float2 at = (pos.xy * float2(1, -1) + 1) / g_point_ndc;
        pos.xy -= step(abs(frac(at) - 0.5), 1.0 / 256) * float2(0.5, -0.5) * g_point_ndc;
    }
    v.sprite = 0;
    if (g_points) {
        float2 size = )" + std::string(info_.writes_point_size ? "clamp(o_pts.x, g_point_limit.x, g_point_limit.y)"
                                                             : "g_point_size") + R"(;
        pos.xy += kCorners[corner] * size * 0.5 * g_point_ndc * pos.w;
        // D3D9's sprite coordinates, 0 at the top left
        v.sprite = kCorners[corner] * float2(0.5, -0.5) + 0.5;
    }
)" + std::string(TitleDepth() ? "" : "    // depth stored reversed\n    pos.z = pos.w - pos.z;\n") +
         R"(    v.pos = pos;
)";
    for (uint32_t k = 0; k < kInterpolators; k++) {
        static const char kC[] = "xyzw";
        std::string pick = "0";
        for (int d = kInterpolators - 1; d >= 0; d--) {
            if (info_.exports >> d & 1) pick = F("link == %d ? o[%d] : ", d, d) + pick;
        }
        s += F("    { uint link = g_vs_link.%c >> %u & 255; v.o[%u] = %s; }\n", kC[k >> 2], (k & 3) * 8, k,
               pick.c_str());
    }
    if (motion) {
        std::string out = kMotionOut;
        if (info_.control_points) out.replace(out.find("RunPrev();"), 10, "PatchInput(id);\n        RunPrev();");
        s += out;
    }
    return s + "    return v;\n}\n";
}

std::string Translator::Entry() const {
    if (!Pixel()) return VertexEntry();
    std::string s = "\nstruct PIn {\n    float4 pos : SV_Position;\n";
    if (Barycentric()) {
        for (uint32_t k = 0; k < 16; k++) s += F("    nointerpolation float4 v%u : TEXCOORD%u;\n", k, k);
        s += "    float3 bary : SV_Barycentrics;\n";
    } else {
        s += "    centroid float4 v[16] : TEXCOORD0;\n";
    }
    s += "    float2 sprite : TEXCOORD16;\n";
    if (opt_.motion) s += "    float4 cur : TEXCOORD17;\n    float4 prev : TEXCOORD18;\n";
    s += R"(    bool front : SV_IsFrontFace;
};

struct POut {
)";
    for (uint32_t i = 0; i < kColorTargets; i++) {
        if (info_.exports >> i & 1) s += F("    float4 c%u : SV_Target%u;\n", i, i);
    }
    if (info_.writes_depth) s += "    float depth : SV_Depth;\n";
    if (!info_.exports && !info_.writes_depth) s += "    float4 c0 : SV_Target0;\n";
    if (opt_.motion) s += F("    float4 motion : SV_Target%u;\n", kMotionTarget);
    s += R"(};

POut main(PIn i) {
)";
    if (Barycentric()) {
        // MSAA: the centre may be outside the triangle
        s += R"(    float3 at = i.bary;
    if (any(at < 0)) {
        at = max(at, 0);
        at /= at.x + at.y + at.z;
    }
)";
        for (uint32_t k = 0; k < 16; k++) {
            s += F("    {\n        float4 v = GetAttributeAtVertex(i.v%u, 0);\n", k);
            s += F("        float4 d1 = GetAttributeAtVertex(i.v%u, 1) - v;\n", k);
            s += F("        float4 d2 = GetAttributeAtVertex(i.v%u, 2) - v;\n", k);
            s += F("        r[%u] = g_in[%u] = v + at.y * d1 + at.z * d2;\n", k, k);
            s += F("        g_dx[%u] = ddx_fine(i.bary.y) * d1 + ddx_fine(i.bary.z) * d2;\n", k);
            s += F("        g_dy[%u] = ddy_fine(i.bary.y) * d1 + ddy_fine(i.bary.z) * d2;\n    }\n", k);
        }
        s += "    if (g_input_shift != 0) {\n";
        s += "        [unroll] for (uint k = 0; k < 16; k++) r[k] -= (g_dx[k] + g_dy[k]) * g_input_shift;\n    }\n";
    } else {
        s += R"(    [unroll] for (uint k = 0; k < 16; k++) r[k] = i.v[k];
    if (g_input_shift != 0) {
        [unroll] for (uint k = 0; k < 16; k++) r[k] -= (ddx_fine(i.v[k]) + ddy_fine(i.v[k])) * g_input_shift;
    }
)";
    }
    // VPOS in title pixels, VFACE in the sign of x
    if (opt_.vpos_reg >= 0) {
        s += "    float2 vpos = floor(i.pos.xy * g_vpos_scale);\n";
        // a memory export's index comes from whole title pixels
        if (!info_.memexport) {
            s += "    if (g_vpos_scale < 1) vpos = max((floor(i.pos.xy) + 0.5) * g_vpos_scale - 0.5, 0);\n";
        }
        s += F("    r[%d] = float4(i.front ? vpos.x : -vpos.x, vpos.y, i.sprite);\n", opt_.vpos_reg & 63);
    }
    if (hooked_ || resolve_fetches_) s += "    g_pixel = i.pos.xy;\n";
    s += "    Run();\n";
    s += Hooks().Output();
    if (opt_.alpha_test) {
        // no switch: it crashes AMD's Linux driver under Proton
        s += R"(    float a = oC[0].a;
    uint order = (a < g_alpha_ref ? 1 : 0) | (a == g_alpha_ref ? 2 : 0) | (a > g_alpha_ref ? 4 : 0);
    bool shown = order != 0 ? (g_alpha_func & order) != 0 : (g_alpha_func & 5) == 5;
    if (!shown) discard;
)";
    }
    s += "    POut o;\n";
    for (uint32_t i = 0; i < kColorTargets; i++) {
        if (!(info_.exports >> i & 1)) continue;
        s += F("    o.c%u = oC[%u] * exp2(g_color_exp[%u]);\n", i, i, i);
        // 7e3 floats end at 31.875 and their alpha is 2 bits of 0 to 1
        s += F("    if (g_float10 >> %u & 1) o.c%u = float4(clamp(o.c%u.rgb, 0, 31.875), saturate(o.c%u.a));\n", i, i,
               i, i);
    }
    if (info_.writes_depth) s += TitleDepth() ? "    o.depth = oDepth;\n" : "    o.depth = 1 - oDepth;\n";
    if (!info_.exports && !info_.writes_depth) s += "    o.c0 = 0;\n";
    if (opt_.motion) s += kMotionPixel;
    s += "    return o;\n}\n";
    return s;
}

std::string Translator::Translate() {
    std::vector<Cf> cfs = ParseControlFlow(code_, dwords_);
    bool branches = std::any_of(cfs.begin(), cfs.end(), [](const Cf& cf) { return cf.Branches(); });
    indent_ = 1;
    one_fetch_ = Pixel() && FetchesOnce(cfs, code_, dwords_);
    if (Structured(cfs)) EmitStraight(cfs);
    else EmitDispatch(cfs);
    if (branches) plain_ = false;
    if (!Pixel()) PositionConstants();
    info_.kills = body_.find("Kill(") != std::string::npos;
    info_.memexport = exports_memory_ && info_.export_stream >= 0;
    if (exports_memory_ && !info_.memexport) info_.unknown++;
    if (info_.control_points) info_.fetches.push_back({UINT16_MAX, 0, 0, true});
    std::string prev = opt_.motion && !Pixel() ? "\nvoid RunPrev() {\n" + PrevBody(body_) + "}\n" : "";
    return Head() + "\nvoid Run() {\n" + body_ + "}\n" + prev + Entry();
}

}  // namespace

std::string TranslateShader(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt,
                            ShaderInfo& info, ShaderTarget target, const FetchLayouts& layouts) {
    info = {};
    std::string hlsl = Translator(stage, code, dwords, opt, info, target, layouts).Translate();
    if (!opt.variant) return hlsl;
    return stage == ShaderStage::Vertex ? Hooks().Vertex(std::move(hlsl), opt.variant)
                                        : Hooks().Pixel(std::move(hlsl), opt.variant);
}

FirstFetch FindFirstFetch(const uint32_t* code, size_t dwords) {
    for (const Cf& cf : ParseControlFlow(code, dwords)) {
        if (cf.Branches()) return {};
        if (!cf.IsExec()) continue;
        bool plain = cf.Op() == kCfExec || cf.Op() == kCfExecEnd;
        if (!plain || !cf.Count() || !(cf.Serialize() & 1) || size_t(cf.Address()) * 3 + 3 > dwords) return {};
        const uint32_t* w = code + cf.Address() * 3;
        Fetch f{w[0], w[1], w[2]};
        bool interpolated = f.Src() < kInterpolators && !f.SrcRel();
        bool plain_2d = f.Dimension() == kDim2D && !f.Unnormalized() && !f.Predicated();
        if (f.Op() != kTextureFetch || !interpolated || !plain_2d) return {};
        return {int8_t(f.Src()), uint8_t(f.CoordComponent(0)), uint8_t(f.CoordComponent(1))};
    }
    return {};
}

void ClearRuntimeOptions(ShaderOptions& o) {
    for (uint32_t i = 0; i < 16; i++) o.export_map[i] = uint8_t(i);
    std::fill(std::begin(o.exp_adjust), std::end(o.exp_adjust), int8_t(0));
    std::fill(std::begin(o.exp_mask), std::end(o.exp_mask), uint8_t(0));
    std::fill(std::begin(o.gamma), std::end(o.gamma), uint8_t(0));
}

void RuntimeOptions::Take(ShaderOptions& vs, ShaderOptions* ps) {
    uint8_t link[16];
    std::fill(std::begin(link), std::end(link), uint8_t(0xff));
    // later export wins, as the translated stores did
    for (uint32_t d = 0; d < 16; d++) link[vs.export_map[d] & 15] = uint8_t(d);
    for (uint32_t i = 0; i < 4; i++) {
        vs_link[i] = link[i * 4] | link[i * 4 + 1] << 8 | link[i * 4 + 2] << 16 | uint32_t(link[i * 4 + 3]) << 24;
    }
    auto pack = [](const ShaderOptions& o, uint32_t* out) {
        for (uint32_t i = 0; i < 16; i++) {
            uint32_t v = 0;
            for (uint32_t h = 0; h < 2; h++) {
                uint32_t t = i * 2 + h;
                uint32_t e = (o.gamma[t] & 15u) << 12;
                if (o.exp_adjust[t] && o.exp_mask[t]) e |= uint8_t(o.exp_adjust[t]) | (o.exp_mask[t] & 15u) << 8;
                v |= e << (16 * h);
            }
            out[i] = v;
        }
    };
    pack(vs, vs_exp);
    if (ps) pack(*ps, ps_exp);
    else std::fill(std::begin(ps_exp), std::end(ps_exp), 0u);
    ClearRuntimeOptions(vs);
    if (ps) ClearRuntimeOptions(*ps);
}

}  // namespace gpu
