#pragma once

namespace gpu {
struct State;
struct DrawArgs;
struct VolumeSpace;
}

namespace shadow_volumes {
bool Space(const gpu::State& s, const gpu::DrawArgs& a, gpu::VolumeSpace& out);
}
