#pragma once
#include <cstddef>
#include <cstdint>

namespace crypto {

// state is kept inside the caller's context buffer (at least 88 bytes)
void ShaInit(void* ctx);
void ShaUpdate(void* ctx, const uint8_t* data, size_t len);
void ShaFinal(void* ctx, uint8_t digest[20]);

// at least 84 bytes; the digest stays in it, from byte 4
void Md5Init(void* ctx);
void Md5Update(void* ctx, const uint8_t* data, size_t len);
void Md5Final(void* ctx);

// at least 100 bytes
void Sha256Init(void* ctx);
void Sha256Update(void* ctx, const uint8_t* data, size_t len);
void Sha256Final(void* ctx, uint8_t digest[32]);

// at least 200 bytes; SHA-384 goes on as SHA-512
void Sha384Init(void* ctx);
void Sha512Init(void* ctx);
void Sha512Update(void* ctx, const uint8_t* data, size_t len);
void Sha512Final(void* ctx, uint8_t digest[64]);

}  // namespace crypto
