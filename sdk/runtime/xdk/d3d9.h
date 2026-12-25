#pragma once
#include <cstdint>

// What a title sends among the GPU's commands
namespace d3d {

// with the dirty bits its setters mark
struct StatePart {
    uint32_t at = 0;  // offset of the copy in the device
    uint32_t bytes = 0;
    uint32_t dirty_at = 0;  // offset of the 64 bit word holding the bits
    uint64_t dirty = 0;
};

// until a setter changes the part
void SendState(uint32_t dev, const StatePart& part, const void* data);

// n values for RenderHooks::Command, in draw order
void Post(uint32_t dev, uint32_t id, const float* p = nullptr, uint32_t n = 0);

}  // namespace d3d
