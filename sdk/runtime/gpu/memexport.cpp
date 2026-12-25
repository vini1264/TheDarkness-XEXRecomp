#include "gpu/memexport.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <utility>

#include "core/log.h"
#include "gpu/backend_common.h"
#include "gpu/shader_object.h"

namespace gpu {
namespace {

using xenos::TexFormat;

struct Layout {
    uint8_t components;
    uint8_t bits;
    bool floats;
    uint32_t Bytes() const { return components * bits / 8u; }
};

Layout LayoutOf(uint32_t format) {
    switch (TexFormat(format)) {
        case TexFormat::k_8: return {1, 8, false};
        case TexFormat::k_8_8: return {2, 8, false};
        case TexFormat::k_8_8_8_8: return {4, 8, false};
        case TexFormat::k_2_10_10_10: return {4, 8, false};  // 10 bits and 2, Component tells
        case TexFormat::k_16: return {1, 16, false};
        case TexFormat::k_16_16: return {2, 16, false};
        case TexFormat::k_16_16_16_16: return {4, 16, false};
        case TexFormat::k_16_FLOAT: return {1, 16, true};
        case TexFormat::k_16_16_FLOAT: return {2, 16, true};
        case TexFormat::k_16_16_16_16_FLOAT: return {4, 16, true};
        case TexFormat::k_32_FLOAT: return {1, 32, true};
        case TexFormat::k_32_32_FLOAT: return {2, 32, true};
        case TexFormat::k_32_32_32_32_FLOAT: return {4, 32, true};
        default: return {};
    }
}

// v in bits as number says, NaN as 0
uint32_t Fixed(float v, uint32_t bits, uint32_t number) {
    bool is_signed = number & 1;
    float top = float((1u << (bits - is_signed)) - 1);
    if (number < 2) v *= top;
    float low = is_signed ? -top - (number == 3) : 0;
    v = std::isnan(v) ? 0 : std::clamp(v, low, top);
    return uint32_t(int32_t(std::lround(v))) & ((1u << bits) - 1);
}

__attribute__((target("f16c"))) uint32_t Half(float v) { return _cvtss_sh(v, 0); }

}  // namespace

// address in words, 2^23, format fields, 2^23 + count
ExportStream FindExportStream(const State& s) {
    bool pixel = s.ps && s.ps->info.memexport;
    const ShaderInfo* info = pixel ? &s.ps->info : &s.vs->info;
    if (!info->memexport || !s.consts) return {};
    const uint8_t* at = s.consts + (pixel ? 256 * 16 : 0) + info->export_stream * 16;
    uint32_t d[4];
    for (uint32_t i = 0; i < 4; i++) d[i] = Be32(at + i * 4);
    if (d[0] >> 30 != 1 || d[1] != 0x4B000000 || d[2] >> 20 != 0x4B0 || d[3] >> 23 != 0x96) return {};
    static constexpr uint8_t kFlips[8] = {0, 1, 3, 2, 7, 15, 0, 0};
    ExportStream e;
    e.base = PhysicalOf(d[0] << 2);
    e.count = Bits(d[3], 0, 23);
    e.format = Bits(d[2], 8, 6);
    e.number = Bits(d[2], 16, 3);
    e.flip = kFlips[Bits(d[2], 0, 3)];
    e.swap = Bits(d[2], 19, 1);
    Layout l = LayoutOf(e.format);
    if (!l.components || (!l.floats && e.number > 3)) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("shader: memory export format %u left out", e.format);
        return {};
    }
    if (uint64_t(e.base) + uint64_t(e.count) * l.Bytes() > mem::kPhysicalSize) return {};
    return e;
}

uint32_t PackExports(const ExportStream& e, const uint8_t* elements) {
    uint32_t written = 0;
    Layout l = LayoutOf(e.format);
    uint32_t bytes = l.Bytes();
    uint8_t* memory = const_cast<uint8_t*>(Guest(0));
    const __m128i unwritten = _mm_set1_epi8(char(kExportUnwritten));
    for (uint32_t i = 0; i < e.count; i++) {
        __m128i element = _mm_loadu_si128(reinterpret_cast<const __m128i*>(elements + size_t(i) * 16));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(element, unwritten)) == 0xFFFF) continue;
        written++;
        float v[4];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(v), element);
        if (e.swap) std::swap(v[0], v[2]);
        uint32_t packed[4] = {};
        uint32_t bit = 0;
        for (uint32_t c = 0; c < l.components; c++) {
            uint32_t bits = l.bits;
            if (TexFormat(e.format) == TexFormat::k_2_10_10_10) bits = c < 3 ? 10 : 2;
            uint32_t value = !l.floats    ? Fixed(v[c], bits, e.number)
                             : bits == 16 ? Half(v[c])
                                          : std::bit_cast<uint32_t>(v[c]);
            packed[bit / 32] |= value << bit % 32;
            bit += bits;
        }
        uint8_t out[16];
        std::memcpy(out, packed, sizeof(out));
        uint32_t at = e.base + i * bytes;
        for (uint32_t b = 0; b < bytes; b++) memory[(at + b) ^ e.flip] = out[b];
    }
    return written;
}

}  // namespace gpu
