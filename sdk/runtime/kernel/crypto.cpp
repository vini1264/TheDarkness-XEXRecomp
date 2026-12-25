#include "kernel/crypto.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace crypto {

namespace {

struct Sha {
    uint32_t bytes;
    uint32_t h[5];
    uint8_t buf[64];
};
static_assert(sizeof(Sha) == 88, "the size of the console's XECRYPT_SHA_STATE");

uint32_t Rol(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }

void Block(Sha& s, const uint8_t* p) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) w[i] = uint32_t(p[i * 4]) << 24 | uint32_t(p[i * 4 + 1]) << 16 | uint32_t(p[i * 4 + 2]) << 8 | p[i * 4 + 3];
    for (int i = 16; i < 80; i++) w[i] = Rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = s.h[0], b = s.h[1], c = s.h[2], d = s.h[3], e = s.h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) f = (b & c) | (~b & d), k = 0x5A827999;
        else if (i < 40) f = b ^ c ^ d, k = 0x6ED9EBA1;
        else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8F1BBCDC;
        else f = b ^ c ^ d, k = 0xCA62C1D6;
        uint32_t t = Rol(a, 5) + f + e + k + w[i];
        e = d;
        d = c;
        c = Rol(b, 30);
        b = a;
        a = t;
    }
    s.h[0] += a;
    s.h[1] += b;
    s.h[2] += c;
    s.h[3] += d;
    s.h[4] += e;
}

// MD5 and SHA-2 fill a block at a time too

struct Md5 {
    uint32_t bytes;
    uint32_t h[4];
    uint8_t buf[64];
};
static_assert(sizeof(Md5) == 0x54, "the size of the console's XECRYPT_MD5_STATE");

template <class Word>
struct Sha2 {
    uint32_t bytes;
    Word h[8];
    uint8_t buf[sizeof(Word) * 16];
};
static_assert(sizeof(Sha2<uint32_t>) == 0x64, "the size of the console's XECRYPT_SHA256_STATE");
static_assert(sizeof(Sha2<uint64_t>) == 0xC8, "the size of the console's XECRYPT_SHA512_STATE");

void Block(Md5& s) {
    static constexpr int kShifts[4][4] = {{7, 12, 17, 22}, {5, 9, 14, 20}, {4, 11, 16, 23}, {6, 10, 15, 21}};
    uint32_t w[16];
    std::memcpy(w, s.buf, sizeof(w));
    uint32_t a = s.h[0];
    uint32_t b = s.h[1];
    uint32_t c = s.h[2];
    uint32_t d = s.h[3];
    for (int i = 0; i < 64; i++) {
        uint32_t f = 0;
        int word = 0;
        switch (i / 16) {
            case 0: f = (b & c) | (~b & d), word = i; break;
            case 1: f = (d & b) | (~d & c), word = 5 * i + 1; break;
            case 2: f = b ^ c ^ d, word = 3 * i + 5; break;
            default: f = c ^ (b | ~d), word = 7 * i; break;
        }
        uint32_t k = uint32_t(std::fabs(std::sin(i + 1.0)) * 4294967296.0);
        uint32_t t = b + Rol(a + f + k + w[word % 16], kShifts[i / 16][i % 4]);
        a = d;
        d = c;
        c = b;
        b = t;
    }
    s.h[0] += a;
    s.h[1] += b;
    s.h[2] += c;
    s.h[3] += d;
}

// SHA-256 takes the upper half of SHA-512's
constexpr uint64_t kSha2Rounds[80] = {
    0x428A2F98D728AE22ull, 0x7137449123EF65CDull, 0xB5C0FBCFEC4D3B2Full, 0xE9B5DBA58189DBBCull,
    0x3956C25BF348B538ull, 0x59F111F1B605D019ull, 0x923F82A4AF194F9Bull, 0xAB1C5ED5DA6D8118ull,
    0xD807AA98A3030242ull, 0x12835B0145706FBEull, 0x243185BE4EE4B28Cull, 0x550C7DC3D5FFB4E2ull,
    0x72BE5D74F27B896Full, 0x80DEB1FE3B1696B1ull, 0x9BDC06A725C71235ull, 0xC19BF174CF692694ull,
    0xE49B69C19EF14AD2ull, 0xEFBE4786384F25E3ull, 0x0FC19DC68B8CD5B5ull, 0x240CA1CC77AC9C65ull,
    0x2DE92C6F592B0275ull, 0x4A7484AA6EA6E483ull, 0x5CB0A9DCBD41FBD4ull, 0x76F988DA831153B5ull,
    0x983E5152EE66DFABull, 0xA831C66D2DB43210ull, 0xB00327C898FB213Full, 0xBF597FC7BEEF0EE4ull,
    0xC6E00BF33DA88FC2ull, 0xD5A79147930AA725ull, 0x06CA6351E003826Full, 0x142929670A0E6E70ull,
    0x27B70A8546D22FFCull, 0x2E1B21385C26C926ull, 0x4D2C6DFC5AC42AEDull, 0x53380D139D95B3DFull,
    0x650A73548BAF63DEull, 0x766A0ABB3C77B2A8ull, 0x81C2C92E47EDAEE6ull, 0x92722C851482353Bull,
    0xA2BFE8A14CF10364ull, 0xA81A664BBC423001ull, 0xC24B8B70D0F89791ull, 0xC76C51A30654BE30ull,
    0xD192E819D6EF5218ull, 0xD69906245565A910ull, 0xF40E35855771202Aull, 0x106AA07032BBD1B8ull,
    0x19A4C116B8D2D0C8ull, 0x1E376C085141AB53ull, 0x2748774CDF8EEB99ull, 0x34B0BCB5E19B48A8ull,
    0x391C0CB3C5C95A63ull, 0x4ED8AA4AE3418ACBull, 0x5B9CCA4F7763E373ull, 0x682E6FF3D6B2B8A3ull,
    0x748F82EE5DEFB2FCull, 0x78A5636F43172F60ull, 0x84C87814A1F0AB72ull, 0x8CC702081A6439ECull,
    0x90BEFFFA23631E28ull, 0xA4506CEBDE82BDE9ull, 0xBEF9A3F7B2C67915ull, 0xC67178F2E372532Bull,
    0xCA273ECEEA26619Cull, 0xD186B8C721C0C207ull, 0xEADA7DD6CDE0EB1Eull, 0xF57D4F7FEE6ED178ull,
    0x06F067AA72176FBAull, 0x0A637DC5A2C898A6ull, 0x113F9804BEF90DAEull, 0x1B710B35131C471Bull,
    0x28DB77F523047D84ull, 0x32CAAB7B40C72493ull, 0x3C9EBE0A15C9BEBCull, 0x431D67C49C100D4Cull,
    0x4CC5D4BECB3E42B6ull, 0x597F299CFC657E2Aull, 0x5FCB6FAB3AD6FAECull, 0x6C44198C4A475817ull,
};
constexpr uint64_t kSha2Start[8] = {
    0x6A09E667F3BCC908ull, 0xBB67AE8584CAA73Bull, 0x3C6EF372FE94F82Bull, 0xA54FF53A5F1D36F1ull,
    0x510E527FADE682D1ull, 0x9B05688C2B3E6C1Full, 0x1F83D9ABFB41BD6Bull, 0x5BE0CD19137E2179ull,
};
constexpr uint64_t kSha384Start[8] = {
    0xCBBB9D5DC1059ED8ull, 0x629A292A367CD507ull, 0x9159015A3070DD17ull, 0x152FECD8F70E5939ull,
    0x67332667FFC00B31ull, 0x8EB44A8768581511ull, 0xDB0C2E0D64F98FA7ull, 0x47B5481DBEFA4FA4ull,
};

template <class Word>
constexpr int kSha2UnusedBits = 64 - int(sizeof(Word) * 8);

// rotations of SHA-256 and SHA-512; third message one shifts
template <class Word>
struct Sha2Bits;
template <>
struct Sha2Bits<uint32_t> {
    static constexpr int kRounds = 64;
    static constexpr int kA[3] = {2, 13, 22};
    static constexpr int kE[3] = {6, 11, 25};
    static constexpr int kW15[3] = {7, 18, 3};
    static constexpr int kW2[3] = {17, 19, 10};
};
template <>
struct Sha2Bits<uint64_t> {
    static constexpr int kRounds = 80;
    static constexpr int kA[3] = {28, 34, 39};
    static constexpr int kE[3] = {14, 18, 41};
    static constexpr int kW15[3] = {1, 8, 7};
    static constexpr int kW2[3] = {19, 61, 6};
};

template <class Word>
Word Mix(Word v, const int (&bits)[3]) {
    return std::rotr(v, bits[0]) ^ std::rotr(v, bits[1]) ^ std::rotr(v, bits[2]);
}

template <class Word>
Word MixMessage(Word v, const int (&bits)[3]) {
    return std::rotr(v, bits[0]) ^ std::rotr(v, bits[1]) ^ (v >> bits[2]);
}

template <class Word>
void Block(Sha2<Word>& s) {
    using Bits = Sha2Bits<Word>;
    Word w[Bits::kRounds] = {};
    for (size_t i = 0; i < sizeof(s.buf); i++) {
        Word& word = w[i / sizeof(Word)];
        word = Word(word << 8 | s.buf[i]);
    }
    for (int i = 16; i < Bits::kRounds; i++)
        w[i] = w[i - 16] + MixMessage(w[i - 15], Bits::kW15) + w[i - 7] + MixMessage(w[i - 2], Bits::kW2);
    Word v[8];
    std::copy(s.h, s.h + 8, v);
    for (int i = 0; i < Bits::kRounds; i++) {
        Word choice = (v[4] & v[5]) ^ (~v[4] & v[6]);
        Word majority = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
        Word k = Word(kSha2Rounds[i] >> kSha2UnusedBits<Word>);
        Word t = v[7] + Mix(v[4], Bits::kE) + choice + k + w[i];
        std::copy_backward(v, v + 7, v + 8);
        v[4] += t;
        v[0] = t + Mix(v[1], Bits::kA) + majority;
    }
    for (int i = 0; i < 8; i++) s.h[i] += v[i];
}

template <class State>
void Feed(State& s, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        s.buf[s.bytes++ % sizeof(s.buf)] = data[i];
        if (s.bytes % sizeof(s.buf) == 0) Block(s);
    }
}

// end mark, zeros and the length in bits
template <class State>
void Pad(State& s, bool little_endian) {
    constexpr size_t kLengthBytes = sizeof(s.buf) / 8;
    uint64_t bits = uint64_t(s.bytes) * 8;
    uint8_t length[kLengthBytes] = {};
    for (size_t i = 0; i < 8; i++) length[little_endian ? i : kLengthBytes - 1 - i] = uint8_t(bits >> (i * 8));
    const uint8_t mark = 0x80;
    const uint8_t zero = 0;
    Feed(s, &mark, 1);
    while (s.bytes % sizeof(s.buf) != sizeof(s.buf) - kLengthBytes) Feed(s, &zero, 1);
    Feed(s, length, kLengthBytes);
}

template <class Word>
void StartSha2(void* ctx, const uint64_t (&start)[8]) {
    Sha2<Word> s{};
    for (int i = 0; i < 8; i++) s.h[i] = Word(start[i] >> kSha2UnusedBits<Word>);
    std::memcpy(ctx, &s, sizeof(s));
}

template <class State>
void Update(void* ctx, const uint8_t* data, size_t len) {
    State s;
    std::memcpy(&s, ctx, sizeof(s));
    Feed(s, data, len);
    std::memcpy(ctx, &s, sizeof(s));
}

template <class Word>
void EndSha2(void* ctx, uint8_t* digest) {
    Sha2<Word> s;
    std::memcpy(&s, ctx, sizeof(s));
    Pad(s, false);
    for (size_t i = 0; i < sizeof(s.h); i++)
        digest[i] = uint8_t(s.h[i / sizeof(Word)] >> ((sizeof(Word) - 1 - i % sizeof(Word)) * 8));
    std::memcpy(ctx, &s, sizeof(s));
}

}  // namespace

void ShaInit(void* ctx) {
    Sha s{};
    s.h[0] = 0x67452301;
    s.h[1] = 0xEFCDAB89;
    s.h[2] = 0x98BADCFE;
    s.h[3] = 0x10325476;
    s.h[4] = 0xC3D2E1F0;
    std::memcpy(ctx, &s, sizeof(s));
}

void ShaUpdate(void* ctx, const uint8_t* data, size_t len) {
    Sha s;
    std::memcpy(&s, ctx, sizeof(s));
    for (size_t i = 0; i < len; i++) {
        s.buf[s.bytes % 64] = data[i];
        s.bytes++;
        if (s.bytes % 64 == 0) Block(s, s.buf);
    }
    std::memcpy(ctx, &s, sizeof(s));
}

void ShaFinal(void* ctx, uint8_t digest[20]) {
    Sha s;
    std::memcpy(&s, ctx, sizeof(s));
    uint64_t bits = uint64_t(s.bytes) * 8;
    uint8_t pad = 0x80;
    ShaUpdate(&s, &pad, 1);
    uint8_t zero = 0;
    while (s.bytes % 64 != 56) ShaUpdate(&s, &zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++) len[i] = uint8_t(bits >> (56 - i * 8));
    ShaUpdate(&s, len, 8);
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 4; j++) digest[i * 4 + j] = uint8_t(s.h[i] >> (24 - j * 8));
    std::memcpy(ctx, &s, sizeof(s));
}

void Md5Init(void* ctx) {
    Md5 s{0, {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476}, {}};
    std::memcpy(ctx, &s, sizeof(s));
}

void Md5Update(void* ctx, const uint8_t* data, size_t len) { Update<Md5>(ctx, data, len); }

void Md5Final(void* ctx) {
    Md5 s;
    std::memcpy(&s, ctx, sizeof(s));
    Pad(s, true);
    std::memcpy(ctx, &s, sizeof(s));
}

void Sha256Init(void* ctx) { StartSha2<uint32_t>(ctx, kSha2Start); }
void Sha256Update(void* ctx, const uint8_t* data, size_t len) { Update<Sha2<uint32_t>>(ctx, data, len); }
void Sha256Final(void* ctx, uint8_t digest[32]) { EndSha2<uint32_t>(ctx, digest); }

void Sha384Init(void* ctx) { StartSha2<uint64_t>(ctx, kSha384Start); }
void Sha512Init(void* ctx) { StartSha2<uint64_t>(ctx, kSha2Start); }
void Sha512Update(void* ctx, const uint8_t* data, size_t len) { Update<Sha2<uint64_t>>(ctx, data, len); }
void Sha512Final(void* ctx, uint8_t digest[64]) { EndSha2<uint64_t>(ctx, digest); }

}  // namespace crypto
