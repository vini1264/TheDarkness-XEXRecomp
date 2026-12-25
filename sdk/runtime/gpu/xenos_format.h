#pragma once
#include <bit>
#include <cstdint>
#include <vector>

#include <dxgiformat.h>

// Xenos texture memory decoding for host upload
namespace xenos {

enum class TexFormat : uint8_t {
    k_1_REVERSE = 0,
    k_1 = 1,
    k_8 = 2,
    k_1_5_5_5 = 3,
    k_5_6_5 = 4,
    k_6_5_5 = 5,
    k_8_8_8_8 = 6,
    k_2_10_10_10 = 7,
    k_8_A = 8,
    k_8_B = 9,
    k_8_8 = 10,
    k_Cr_Y1_Cb_Y0_REP = 11,
    k_Y1_Cr_Y0_Cb_REP = 12,
    k_16_16_EDRAM = 13,
    k_8_8_8_8_A = 14,
    k_4_4_4_4 = 15,
    k_10_11_11 = 16,
    k_11_11_10 = 17,
    k_DXT1 = 18,
    k_DXT2_3 = 19,
    k_DXT4_5 = 20,
    k_16_16_16_16_EDRAM = 21,
    k_24_8 = 22,
    k_24_8_FLOAT = 23,
    k_16 = 24,
    k_16_16 = 25,
    k_16_16_16_16 = 26,
    k_16_EXPAND = 27,
    k_16_16_EXPAND = 28,
    k_16_16_16_16_EXPAND = 29,
    k_16_FLOAT = 30,
    k_16_16_FLOAT = 31,
    k_16_16_16_16_FLOAT = 32,
    k_32 = 33,
    k_32_32 = 34,
    k_32_32_32_32 = 35,
    k_32_FLOAT = 36,
    k_32_32_FLOAT = 37,
    k_32_32_32_32_FLOAT = 38,
    k_32_AS_8 = 39,
    k_32_AS_8_8 = 40,
    k_16_MPEG = 41,
    k_16_16_MPEG = 42,
    k_8_INTERLACED = 43,
    k_32_AS_8_INTERLACED = 44,
    k_32_AS_8_8_INTERLACED = 45,
    k_16_INTERLACED = 46,
    k_16_MPEG_INTERLACED = 47,
    k_16_16_MPEG_INTERLACED = 48,
    k_DXN = 49,
    k_8_8_8_8_AS_16_16_16_16 = 50,
    k_DXT1_AS_16_16_16_16 = 51,
    k_DXT2_3_AS_16_16_16_16 = 52,
    k_DXT4_5_AS_16_16_16_16 = 53,
    k_2_10_10_10_AS_16_16_16_16 = 54,
    k_10_11_11_AS_16_16_16_16 = 55,
    k_11_11_10_AS_16_16_16_16 = 56,
    k_32_32_32_FLOAT = 57,
    k_DXT3A = 58,
    k_DXT5A = 59,
    k_CTX1 = 60,
    k_DXT3A_AS_1_1_1_1 = 61,
    k_8_8_8_8_GAMMA_EDRAM = 62,
    k_2_10_10_10_FLOAT_EDRAM = 63,
};

enum class Endian : uint8_t { None, Swap8In16, Swap8In32, Swap16In32 };
enum class Dimension : uint8_t { D1, D2, D3, Cube };
enum class Sign : uint8_t { Unsigned, Signed, Biased, Gamma };

struct TextureFetch {
    uint32_t base = 0;
    uint32_t mip_base = 0;  // 0 without mips
    TexFormat format = TexFormat::k_8;
    Endian endian = Endian::None;
    Dimension dimension = Dimension::D2;
    bool tiled = false;
    bool packed_mips = false;
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    uint32_t pitch = 0;   // multiple of 32
    uint8_t swizzle[4] = {0, 1, 2, 3};  // 0-3 component, 4 zero, 5 one
    Sign sign[4] = {};
    uint32_t mip_min = 0;
    uint32_t mip_max = 0;
    uint32_t mag_filter = 0;
    uint32_t min_filter = 0;
    uint32_t mip_filter = 0;
    uint32_t aniso = 0;  // log2, 0 off
    uint32_t clamp[3] = {};
    int32_t lod_bias = 0;  // 1/32 steps
    int32_t exp_adjust = 0;
};

TextureFetch DecodeTextureFetch(const uint32_t dwords[6]);

// float formats: exp adjust leaves them
inline bool FloatFormat(TexFormat f) {
    switch (f) {
        case TexFormat::k_24_8_FLOAT:
        case TexFormat::k_16_FLOAT:
        case TexFormat::k_16_16_FLOAT:
        case TexFormat::k_16_16_16_16_FLOAT:
        case TexFormat::k_32_FLOAT:
        case TexFormat::k_32_32_FLOAT:
        case TexFormat::k_32_32_32_32_FLOAT:
        case TexFormat::k_32_32_32_FLOAT:
        case TexFormat::k_2_10_10_10_FLOAT_EDRAM: return true;
        default: return false;
    }
}

inline void ExpAdjust(const TextureFetch& t, int8_t& adjust, uint8_t& mask) {
    adjust = 0;
    mask = 0;
    if (!t.exp_adjust || FloatFormat(t.format)) return;
    adjust = int8_t(t.exp_adjust);
    for (uint32_t c = 0; c < 4; c++)
        if (t.swizzle[c] < 4) mask |= uint8_t(1u << c);
}

enum class Convert : uint8_t {
    None,
    Unsupported,
    k565,
    k1555,
    k655,
    k4444,
    k10_11_11,
    k11_11_10,
    kDepth24,
    kDepth24Float,
    kCtx1,
    kDxt3a,
};

struct FormatInfo {
    uint8_t block;
    uint8_t bytes;
    DXGI_FORMAT host;
    DXGI_FORMAT host_signed;  // UNKNOWN when the host has no signed form
    uint8_t host_block;
    uint8_t host_bytes;
    Convert convert;
};

const FormatInfo& Info(TexFormat f);

void SwapEndian(uint8_t* p, size_t n, Endian e);

// to 20e4, cut toward zero; inline, called per texel
inline uint32_t Depth24FloatBits(float d) {
    if (!(d > 0)) return 0;
    if (d >= 2) return 0xFFFFFF;
    uint32_t bits = std::bit_cast<uint32_t>(d);
    int e = int(bits >> 23) - 112;
    // below 2^-14 the exponent is 0 and the mantissa counts steps of 2^-34
    if (e <= 0) return uint32_t(d * 17179869184.0f);
    return uint32_t(e) << 20 | (bits >> 3 & 0xFFFFF);
}

// a depth buffer's resolve as a texture
inline bool IsDepthFormat(TexFormat f) { return f == TexFormat::k_24_8 || f == TexFormat::k_24_8_FLOAT; }

// 32x32 block macro tiles of 8x2 micro tiles
inline uint32_t TiledOffset2D(uint32_t x, uint32_t y, uint32_t pitch, uint32_t log2_bytes) {
    uint32_t aligned = (pitch + 31) & ~31u;
    uint32_t macro = ((x >> 5) + (y >> 5) * (aligned >> 5)) << (log2_bytes + 7);
    uint32_t micro = ((x & 7) + ((y & 6) << 2)) << log2_bytes;
    uint32_t offset = macro + ((micro & ~15u) << 1) + (micro & 15) + ((y & 8) << (3 + log2_bytes)) + ((y & 1) << 4);
    uint32_t bank_pipe = (((y & 8) >> 2) + (x >> 3)) & 3;
    uint32_t bytes = ((offset & ~511u) << 3) + ((offset & 448) << 2) + (offset & 63);
    bytes += ((y & 16) << 7) + (bank_pipe << 6);
    return bytes >> log2_bytes;
}
uint32_t TiledOffset3D(uint32_t x, uint32_t y, uint32_t z, uint32_t pitch, uint32_t height, uint32_t log2_bytes);

struct Level {
    uint32_t width;
    uint32_t height;
    uint32_t pitch_blocks;
    uint32_t rows_blocks;
    uint32_t address;
    uint32_t face_stride;
    uint32_t bytes;        // a face or slice spans
    uint32_t x = 0;  // blocks in from the address, for a level in the packed mip tail
    uint32_t y = 0;
};

// level 0 and its mips, the packed tail's included
std::vector<Level> Levels(const TextureFetch& t);
// packed tail bytes cut to the last block read; slow
std::vector<Level> TrimTail(const TextureFetch& t, std::vector<Level> levels);

void LoadLevel(const uint8_t* guest, const TextureFetch& t, const Level& l, uint32_t slice, std::vector<uint8_t>& out,
               uint32_t& row_pitch);

}  // namespace xenos
