#pragma once
// Stencil shadow volumes, each closed piece drawn within its own depth range
#include <cstdint>
#include <memory>
#include <vector>

#include "gpu/state.h"

namespace gpu {

// how a title places a volume: w = x * by[0] + y * by[1] + z * by[2] + at
struct VolumeSpace {
    float by[3];   // for the stream's big endian u16 xyz
    float at;
    float z_by_w;  // clip z = w * z_by_w + z_at
    float z_at;
};

struct Volume;

struct VolumePart {
    uint32_t first;
    uint32_t count;
    float near_z;  // host depth
    float far_z;
};

struct VolumeCut {
    std::shared_ptr<const Volume> volume;
    std::vector<uint32_t> order;  // pieces, by depth
    std::vector<VolumePart> parts;
    uint32_t count = 0;  // of indices
};

// counts faces both ways without writing depth: a closed piece adds nothing past its depths
bool IsVolume(const State& s, const DrawArgs& a);
// false: draw it whole; frame: presents so far, from any thread
bool CutVolume(const State& s, const DrawArgs& a, uint64_t frame, VolumeCut& out);
void WriteIndices(const VolumeCut& cut, uint32_t* out);

}  // namespace gpu
