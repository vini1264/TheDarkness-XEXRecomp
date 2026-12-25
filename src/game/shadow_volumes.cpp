// Shadow volumes: where their shader puts a corner
#include "game/shadow_volumes.h"

#include <cstring>

#include "gpu/shader_object.h"
#include "gpu/volumes.h"
#include "gpu/xenos_format.h"

namespace shadow_volumes {
namespace {

constexpr uint64_t kShader = 0x7cdf4927c950eb61;
constexpr uint32_t kFormat = 26 | gpu::kFetchInteger;  // four u16
constexpr uint32_t kSwizzle = 0x4C1;                   // y x w z of the swapped words

void Constant(const gpu::State& s, uint32_t i, float out[4]) {
    for (uint32_t k = 0; k < 4; k++) {
        uint32_t v;
        std::memcpy(&v, s.consts + i * 16 + k * 4, 4);
        v = __builtin_bswap32(v);
        std::memcpy(&out[k], &v, 4);
    }
}

}  // namespace

bool Space(const gpu::State& s, const gpu::DrawArgs& a, gpu::VolumeSpace& out) {
    const gpu::StreamFetch& sf = a.streams[0];
    if (!s.vs || s.vs->hash != kShader || !s.consts) return false;
    if ((sf.fetch.format & 0xFF) != kFormat || sf.fetch.swizzle != kSwizzle || sf.fetch.stride != 8) return false;
    if (sf.endian != uint32_t(xenos::Endian::Swap8In32)) return false;
    // corner = xyz * scale + move, then the camera's
    float eye[4], z[4], w[4], scale[4], move[4];
    Constant(s, 2, z);
    Constant(s, 3, w);
    Constant(s, 7, eye);
    Constant(s, 76, scale);
    Constant(s, 77, move);
    if (scale[3] != 1 || move[3] != 0 || eye[3] != 0 || w[3] != 0) return false;
    double at = 0;
    float square = 0;
    float both = 0;
    for (uint32_t k = 0; k < 3; k++) {
        out.by[k] = scale[k] * w[k];
        at += (double(move[k]) + eye[k]) * w[k];
        square += w[k] * w[k];
        both += z[k] * w[k];
    }
    if (square <= 0) return false;
    out.at = float(at);
    out.z_by_w = both / square;
    out.z_at = z[3];
    return true;
}

}  // namespace shadow_volumes
