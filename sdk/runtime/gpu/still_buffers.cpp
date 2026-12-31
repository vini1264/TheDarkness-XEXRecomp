#include "gpu/still_buffers.h"

#include <algorithm>

#include "gpu/backend_common.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

constexpr uint32_t kLongestWait = 4096;
constexpr uint32_t kLargest = 16u << 20;
// spreads a new level over a few presents
constexpr uint32_t kPresentBytes = 4u << 20;
constexpr uint32_t kPresentStores = 64;
constexpr uint64_t kRenewAfter = 600;  // presents
constexpr uint32_t kAlign = 16;
constexpr uint64_t kVertexKey = 1ull << 63;
constexpr uint64_t kPointKey = 1ull << 62;
constexpr uint32_t kFewPoints = 256;  // cheap enough to make again

// false for host memory, which can't be watched
bool Physical(const uint8_t* p, uint32_t& pa) {
    uint64_t va = uint64_t(p - mem::Base());
    if (va > UINT32_MAX || !mem::InPhysical(uint32_t(va))) return false;
    pa = mem::PhysicalFromVirtual(uint32_t(va));
    return true;
}

}  // namespace

StillDraw StillBuffers::Place(const DrawArgs& a, const ShaderInfo& vs, bool direct, uint64_t present,
                              const Store& store) {
    StillDraw d;
    if (present_ != present) {
        present_ = present;
        stored_ = 0;
        stores_ = 0;
    }
    if (a.fenced) d.vertices = PlaceStreams(a, vs, store, d);
    if (a.prim == kPrimPointList && !a.indices) d.indices = PlacePoints(a, store, d);
    else if (a.fenced && direct && a.indices) d.indices = PlaceIndices(a, store, d);
    return d;
}

bool StillBuffers::Renew(uint64_t present) {
    if (!full_ || present - renewed_ < kRenewAfter) return false;
    std::fill(entries_.begin(), entries_.end(), Entry{});
    used_ = 0;
    full_ = false;
    renewed_ = present;
    return true;
}

// a new key takes the slot unused the longest
StillBuffers::Entry& StillBuffers::Find(uint64_t key) {
    constexpr size_t kProbes = 4;
    uint64_t h = key * 0x9E3779B97F4A7C15ull;
    Entry* oldest = nullptr;
    for (size_t i = 0; i < kProbes; i++) {
        Entry& e = entries_[(size_t(h >> 40) + i) & (kEntries - 1)];
        if (e.key == key) return e;
        if (!oldest || e.present < oldest->present) oldest = &e;
    }
    *oldest = {};
    oldest->key = key;
    return *oldest;
}

// keyed by the buffer's end: a stream may start anywhere
bool StillBuffers::PlaceStreams(const DrawArgs& a, const ShaderInfo& vs, const Store& store, StillDraw& d) {
    size_t count = vs.fetches.size();
    if (!count || count > StillDraw::kFetches || !a.streams) return false;
    bool all = true;
    for (size_t k = 0; k < count; k++) {
        const StreamFetch& sf = a.streams[k];
        if (!sf.data || sf.size <= sf.first) continue;  // reads no buffer
        const StreamFetch* last = k ? &a.streams[k - 1] : nullptr;
        if (last && last->data == sf.data && last->first == sf.first && last->size == sf.size) {
            d.streams[k] = d.streams[k - 1];
            continue;
        }
        uint32_t size = sf.size - sf.first;
        uint32_t pa = 0;
        if (size > kLargest || !Physical(sf.data, pa)) return false;
        Entry& e = Find(kVertexKey | (pa + size));
        // new, or starts before what is stored
        if (!e.size || pa < e.pa) {
            e.pa = pa;
            e.size = size;
            e.at = kNowhere;
            e.writes = mem::WriteSum(e.pa, e.size);
        }
        if (!Held(e)) {
            if (!Ready(e, e.size)) {
                all = false;
                continue;
            }
            store(e.at, sf.data - (pa - e.pa), e.size);
        }
        d.streams[k] = e.at + (pa - e.pa) - sf.first;
    }
    return all;
}

bool StillBuffers::PlaceIndices(const DrawArgs& a, const Store& store, StillDraw& d) {
    uint32_t pa = 0;
    uint32_t size = a.count * (a.index32 ? 4 : 2);
    if (!a.count || a.count > kLargest / 4 || !Physical(a.indices, pa)) return false;
    uint64_t format = uint64_t(a.index32) | uint64_t(a.index_endian) << 1;
    Entry& e = Find(pa | uint64_t(a.count) << 29 | format << 53);
    if (!e.size) {
        e.pa = pa;
        e.size = size;
        e.writes = mem::WriteSum(pa, size);
    }
    if (!Held(e)) {
        if (!Ready(e, a.count * 4)) return false;
        indices_.resize(a.count);
        xenos::Endian endian = xenos::Endian(a.index_endian);
        bool swap = endian == xenos::Endian::Swap8In16;
        IndexRange r = a.index32 ? CopyIndices32(a.indices, a.count, endian, indices_.data())
                                 : CopyIndices16(a.indices, a.count, swap, indices_.data());
        e.min = r.min;
        e.max = r.max;
        store(e.at, indices_.data(), a.count * 4);
    }
    if (e.min > e.max) return false;
    d.index_at = e.at;
    d.count = a.count;
    d.min = e.min;
    d.max = e.max;
    return true;
}

// a quad a point, the corner in the index's low 3 bits
bool StillBuffers::PlacePoints(const DrawArgs& a, const Store& store, StillDraw& d) {
    constexpr uint32_t kCorners = 6;
    if (a.count < kFewPoints || a.count > kLargest / (kCorners * 4)) return false;
    Entry& e = Find(kPointKey | uint64_t(a.count) << 32 | a.start);
    d.count = a.count * kCorners;
    if (e.at == kNowhere) {
        if (!Settled(e)) return false;
        e.at = Room(d.count * 4);
        if (e.at == kNowhere) return false;
        indices_.clear();
        for (uint32_t v = a.start; v < a.start + a.count; v++) {
            for (uint32_t c = 0; c < kCorners; c++) indices_.push_back(v << 3 | c);
        }
        store(e.at, indices_.data(), d.count * 4);
    }
    e.present = present_;
    d.index_at = e.at;
    d.min = a.start;
    d.max = a.start + a.count - 1;
    return true;
}

uint32_t StillBuffers::Room(uint32_t bytes) {
    uint32_t at = (used_ + kAlign - 1) & ~(kAlign - 1);
    if (at + bytes > kStillBytes) {
        full_ = true;
        return kNowhere;
    }
    used_ = at + bytes;
    stored_ += bytes;
    stores_++;
    return at;
}

bool StillBuffers::Held(Entry& e) {
    if (e.at == kNowhere) return false;
    e.present = present_;
    uint64_t writes = mem::Writes();
    if (writes == e.writes_seen) return true;
    if (Written(e)) return false;
    e.writes_seen = writes;
    return true;
}

bool StillBuffers::Written(Entry& e) {
    uint64_t writes = mem::WriteSum(e.pa, e.size);
    if (writes == e.writes) return false;
    e.writes = writes;
    e.at = kNowhere;
    e.presents = 0;
    e.wait = std::min(e.wait * 2, kLongestWait);
    return true;
}

// long enough without a write, within this present's share
bool StillBuffers::Settled(Entry& e) {
    if (e.present != present_) {
        e.present = present_;
        e.presents++;
    }
    return e.presents >= e.wait && !full_ && stores_ < kPresentStores && stored_ < kPresentBytes;
}

bool StillBuffers::Ready(Entry& e, uint32_t bytes) {
    if (!Settled(e) || Written(e)) return false;
    uint32_t at = Room(bytes);
    if (at == kNowhere) return false;
    // before the bytes are read, so no write is missed
    e.writes_seen = mem::Writes();
    if (!mem::Watch(e.pa, e.size)) {
        e.presents = 0;
        e.wait = kLongestWait;
        return false;
    }
    e.at = at;
    return true;
}

}  // namespace gpu
