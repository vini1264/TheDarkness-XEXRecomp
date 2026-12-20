#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Xenos microcode to HLSL
namespace gpu {

enum class ShaderStage : uint8_t { Vertex, Pixel };
// DXIL for D3D12, DXBC for D3D11, SPIR-V for Vulkan
enum class ShaderTarget : uint8_t { Dxil, Dxbc, Spirv };
constexpr size_t kShaderTargets = 3;
constexpr uint32_t kDxbcSamplers = 16;
constexpr uint32_t kDxbcVertexSlot = 32;
// SPIR-V bindings per register kind
constexpr uint32_t kSpirvPixelFloats = 6;
constexpr uint32_t kSpirvVertexBinding = 16;
constexpr uint32_t kSpirvPassTexture = 16;
constexpr uint32_t kSpirvPassSampler = 32;
constexpr uint32_t kSpirvPassStorage = 48;
constexpr uint32_t kSpirvSamplerBinding = 64;

// instruction filters, else the fetch constant's
inline constexpr uint8_t kFilterFromFetch = 3;
inline constexpr uint8_t kAnisoFromFetch = 7;

struct TextureBinding {
    uint8_t fetch = 0;
    uint8_t dimension = 0;
    uint8_t mag = kFilterFromFetch;
    uint8_t min = kFilterFromFetch;
    uint8_t mip = kFilterFromFetch;
    uint8_t aniso = kAnisoFromFetch;
};

// vertex fetch: the draw fills its constant from the declaration
struct VertexFetch {
    uint16_t address = 0;
    uint8_t fetch = 0;
    uint8_t dst = 0;
    bool anywhere = false;  // index computed by the shader
};

struct ShaderInfo {
    std::vector<TextureBinding> textures;
    std::vector<VertexFetch> fetches;
    uint32_t exports = 0;
    bool writes_depth = false;
    bool writes_point_size = false;
    bool kills = false;
    bool memexport = false;
    bool fetch_anywhere = false;
    uint32_t unknown = 0;  // not understood, translated as zero
    uint64_t constants[2] = {};  // a bit per two float constants
    std::vector<uint8_t> sampler_slots;
};

struct ShaderOptions {
    uint8_t export_map[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    int8_t vpos_reg = -1;  // -1 none
    bool alpha_test = false;
    uint8_t tex_flags[32] = {};
    bool flat[32] = {};  // 3D fetch of a 2D texture, sampled as 2D
    // fetch exponent adjust on fixed point texels
    int8_t exp_adjust[32] = {};
    uint8_t exp_mask[32] = {};
    bool deep[32] = {};  // 2D fetch of a 3D texture, sampled as 3D
    bool motion = false;
    bool sampler_heap = false;
    bool title_depth = false;  // for titles that keep far at 0 themselves
    uint8_t unused[3] = {};  // multiple of 8: titles write options as bytes
};
constexpr uint32_t kSamplerHeapSlots = 2048;  // D3D12's most shader visible samplers
constexpr uint32_t kMotionTarget = 4;


// compare of a value against the last 2D fetches (extension hook)
struct CompareSite {
    uint32_t texture = 0;
    uint8_t flags = 0;
    std::string sampler;
    std::string coords;
    std::string value;
    bool flipped = false;
};

struct ShaderHooks {
    virtual ~ShaderHooks() = default;
    virtual std::string Constants() const { return "    float4 g_ext;\n"; }
    virtual std::string Fetched(uint32_t /*i*/, uint8_t /*flags*/) const { return {}; }
    // empty keeps it
    virtual std::string Compare(const CompareSite&) const { return {}; }
    virtual std::string Helpers() const { return {}; }
    virtual std::string Position() const { return {}; }
    virtual std::string Output() const { return {}; }
};
inline const ShaderHooks* g_shader_hooks = nullptr;

// DXBC b4: per-texture swizzles
std::string TranslateShader(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt,
                            ShaderInfo& info, ShaderTarget target = ShaderTarget::Dxil);

struct FirstFetch {
    int8_t reg = -1;
    uint8_t x = 0;
    uint8_t y = 1;
};
FirstFetch FindFirstFetch(const uint32_t* code, size_t dwords);

// b1: 256 bools and 32 loop constants
struct FlowConstants {
    uint32_t bools[8];
    uint32_t loops[32];
};

// b2: options read per draw instead of translated
struct RuntimeOptions {
    // 0xff none
    uint32_t vs_link[4];
    uint32_t vs_exp[16];
    uint32_t ps_exp[16];
    void Take(ShaderOptions& vs, ShaderOptions* ps);
};
// reset: same shader for any value
void ClearRuntimeOptions(ShaderOptions& o);

struct DrawConstants {
    float ndc_scale[4];
    float ndc_offset[4];
    uint32_t alpha_func;  // 0 never to 7 always
    float alpha_ref;
    float vpos_scale;
    uint32_t vtx_fmt;  // PA_CL_VTE_CNTL bits 8-10
    float ext[4];
    float clip[6][4];
    int32_t base_vertex;  // as on the console
    float input_shift;
    uint32_t resolved_ps;
    float resolve_shift;  // so a texel reads where the console's would
    uint32_t vs_samplers[32];
    uint32_t ps_samplers[32];
    uint32_t point_ps;
    uint32_t wide_ps;  // averaged over the console's texels
    float wide_scale;
    uint32_t points;  // 6 vertices a point
    float point_size[2];
    float point_limit[2];
    float point_ndc[2];
    float centre_shift;  // (scale - 1) / 2
    uint32_t unused[1];  // cbuffer arrays start on 16 bytes
    RuntimeOptions runtime;
};

// b3, per fetch instruction
struct VertexFetchConstant {
    uint32_t address;
    uint32_t stride;
    uint32_t format;  // format, signed, integer, endian from bit 8, exp adjust from 10
    uint32_t swizzle;  // 3 bits: 0-3 component, 4 zero, 5 one
};
enum : uint32_t { kFetchSigned = 1 << 6, kFetchInteger = 1 << 7 };

}  // namespace gpu
