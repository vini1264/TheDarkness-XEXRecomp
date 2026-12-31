#include "gpu/embedded.h"

#include <algorithm>
#include <cstring>

namespace gpu {
namespace {

// packed: literal count, literals, match length, distance; repeated
constexpr size_t kMinMatch = 6;
constexpr size_t kGoodMatch = 1024;  // long enough to stop looking
constexpr int kTries = 96;
constexpr uint32_t kHashBits = 20;
constexpr uint32_t kNone = 0xFFFFFFFF;

void PutCount(std::vector<uint8_t>& out, size_t v) {
    for (; v >= 0x80; v >>= 7) out.push_back(uint8_t(v) | 0x80);
    out.push_back(uint8_t(v));
}

uint32_t HashAt(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, kMinMatch);
    return uint32_t(v * 0x9E3779B97F4A7C15ull >> (64 - kHashBits));
}

}  // namespace

std::vector<uint8_t> Pack(const std::vector<uint8_t>& data) {
    const size_t n = data.size();
    std::vector<uint8_t> out;
    std::vector<uint32_t> last(size_t(1) << kHashBits, kNone);
    std::vector<uint32_t> before(n, kNone);  // earlier place with the same hash
    auto add = [&](size_t at) {
        if (n - at < kMinMatch) return;
        uint32_t& head = last[HashAt(&data[at])];
        before[at] = head;
        head = uint32_t(at);
    };
    size_t literals = 0;  // where the pending ones start
    for (size_t at = 0; at < n;) {
        size_t best = 0;
        size_t from = 0;
        uint32_t c = n - at >= kMinMatch ? last[HashAt(&data[at])] : kNone;
        for (int tries = 0; c != kNone && tries < kTries && best < kGoodMatch; tries++, c = before[c]) {
            if (at + best < n && data[c + best] != data[at + best]) continue;
            size_t length = 0;
            while (at + length < n && data[c + length] == data[at + length]) length++;
            if (length > best) best = length, from = c;
        }
        if (best < kMinMatch) {
            add(at++);
            continue;
        }
        PutCount(out, at - literals);
        out.insert(out.end(), data.begin() + literals, data.begin() + at);
        PutCount(out, best);
        PutCount(out, at - from);
        for (size_t end = at + best; at < end; at++) add(at);
        literals = at;
    }
    PutCount(out, n - literals);
    out.insert(out.end(), data.begin() + literals, data.end());
    return out;
}

bool Unpack(const void* packed, size_t bytes, std::vector<uint8_t>& out, size_t size) {
    const uint8_t* p = static_cast<const uint8_t*>(packed);
    const uint8_t* end = p + bytes;
    auto count = [&] {
        size_t v = 0;
        for (int shift = 0; p < end && shift < 64; shift += 7) {
            uint8_t b = *p++;
            v |= size_t(b & 0x7F) << shift;
            if (!(b & 0x80)) break;
        }
        return v;
    };
    out.resize(size);
    for (size_t at = 0;;) {
        size_t literals = count();
        if (literals > size - at || literals > size_t(end - p)) return false;
        if (literals) std::memcpy(&out[at], p, literals);
        p += literals;
        at += literals;
        if (at == size) return true;
        size_t length = count();
        size_t distance = count();
        if (!length || length > size - at || !distance || distance > at) return false;
        // overlaps repeat the last bytes
        for (size_t left = length; left;) {
            size_t step = std::min(left, distance);
            std::memcpy(&out[at], &out[at - distance], step);
            at += step;
            left -= step;
        }
    }
}

}  // namespace gpu
