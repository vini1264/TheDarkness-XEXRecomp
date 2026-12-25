#pragma once
// Memory exports: guest memory a shader writes
#include <cstddef>
#include <cstdint>

#include "gpu/state.h"

namespace gpu {

struct ExportStream {
    uint32_t base = 0;    // physical address
    uint32_t count = 0;   // elements, 0 for no stream
    uint32_t format = 0;  // xenos::TexFormat
    uint32_t number = 0;  // 0 unorm, 1 snorm, 2 uint, 3 sint
    uint32_t flip = 0;    // xor of a byte's address, the stream's endian swap
    bool swap = false;    // red and blue

    size_t Bytes() const { return size_t(count) * 16; }
};

constexpr int kExportUnwritten = 0xFF;  // every byte of an element no shader wrote

// count 0: none, or a format not packed here
ExportStream FindExportStream(const State& s);
// the written elements into guest memory; how many
uint32_t PackExports(const ExportStream& e, const uint8_t* elements);

}  // namespace gpu
