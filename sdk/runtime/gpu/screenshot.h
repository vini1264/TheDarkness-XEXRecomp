#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace gpu {

inline std::atomic<bool> g_screenshot{false};

// B8G8R8A8 rows, or R16G16B16A16 ones; written on a thread
void SaveScreenshot(uint32_t w, uint32_t h, const uint8_t* bgra, size_t pitch, bool rgba16 = false);

}  // namespace gpu
