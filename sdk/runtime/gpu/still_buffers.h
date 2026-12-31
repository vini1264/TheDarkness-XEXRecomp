#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "gpu/state.h"

namespace gpu {

constexpr uint32_t kStillBytes = 64u << 20;

struct StillDraw {
    static constexpr size_t kFetches = 16;
    bool vertices = false;  // all streams, or none
    bool indices = false;
    uint32_t streams[kFetches] = {};  // by ShaderInfo::fetches
    uint32_t index_at = 0;
    uint32_t count = 0;
    uint32_t min = 0;
    uint32_t max = 0;
};

// two lines of a draw a batch places soon
inline void PrefetchDraw(const void* p) {
    __builtin_prefetch(p);
    __builtin_prefetch(static_cast<const char*>(p) + 64);
}

// unwritten vertices and indices kept in video memory
class StillBuffers {
public:
    using Store = std::function<void(uint32_t at, const void* bytes, uint32_t size)>;

    // direct: indices drawn as they are
    StillDraw Place(const DrawArgs& a, const ShaderInfo& vs, bool direct, uint64_t present, const Store& store);
    // full for a while: true asks for a new buffer
    bool Renew(uint64_t present);

private:
    static constexpr uint32_t kNowhere = ~0u;
    static constexpr uint32_t kFirstWait = 8;
    static constexpr size_t kEntries = 16384;  // a power of two

    struct Entry {
        uint64_t key = 0;
        uint32_t pa = 0;
        uint32_t size = 0;
        uint32_t at = kNowhere;
        uint32_t min = 0;
        uint32_t max = 0;
        uint64_t writes = 0;       // to its pages
        uint64_t writes_seen = 0;  // to any page
        uint64_t present = 0;      // last draw
        uint32_t presents = 0;     // without a write
        uint32_t wait = kFirstWait;  // presents needed, doubled by each write
    };

    bool PlaceStreams(const DrawArgs& a, const ShaderInfo& vs, const Store& store, StillDraw& d);
    bool PlaceIndices(const DrawArgs& a, const Store& store, StillDraw& d);
    bool PlacePoints(const DrawArgs& a, const Store& store, StillDraw& d);
    Entry& Find(uint64_t key);
    bool Held(Entry& e);
    bool Settled(Entry& e);
    bool Ready(Entry& e, uint32_t bytes);
    uint32_t Room(uint32_t bytes);
    bool Written(Entry& e);

    std::vector<Entry> entries_ = std::vector<Entry>(kEntries);
    std::vector<uint32_t> indices_;
    uint32_t used_ = 0;
    uint64_t present_ = 0;
    uint32_t stored_ = 0;  // bytes this present
    uint32_t stores_ = 0;
    uint64_t renewed_ = 0;
    bool full_ = false;
};

}  // namespace gpu
