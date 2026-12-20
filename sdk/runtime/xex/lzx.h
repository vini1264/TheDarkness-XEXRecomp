#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xex {

// LZX decoder for XEX2 normal compression
bool LzxDecompress(const uint8_t* in, size_t size, uint32_t window, size_t out_size, std::vector<uint8_t>& out);
// delta patches: matches may reach into reference
bool LzxDecompress(const uint8_t* in, size_t size, uint32_t window, const uint8_t* reference, size_t reference_size,
                   size_t out_size, std::vector<uint8_t>& out);

}  // namespace xex
