#pragma once
#include <cstddef>
#include <cstdint>

namespace crypto {

// state lives in the caller's buffer (92+ bytes)
void ShaInit(void* ctx);
void ShaUpdate(void* ctx, const uint8_t* data, size_t len);
void ShaFinal(void* ctx, uint8_t digest[20]);

}  // namespace crypto
