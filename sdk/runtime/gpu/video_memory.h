#pragma once
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <vector>

#include "kernel/memory.h"

namespace gpu {

// a block's free ranges, first fit
class Ranges {
public:
    Ranges() = default;
    explicit Ranges(uint64_t size) : size_(size), free_{{0, size}} {}

    bool Take(uint64_t size, uint64_t align, uint64_t& at) {
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            uint64_t first = it->first;
            uint64_t end = first + it->second;
            uint64_t start = (first + align - 1) & ~(align - 1);
            if (start + size > end) continue;
            free_.erase(it);
            if (start > first) free_[first] = start - first;
            if (start + size < end) free_[start + size] = end - start - size;
            at = start;
            return true;
        }
        return false;
    }

    // joins free neighbours
    void Give(uint64_t start, uint64_t size) {
        auto next = free_.lower_bound(start);
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == start) {
                start = prev->first;
                size += prev->second;
                free_.erase(prev);
            }
        }
        if (next != free_.end() && start + size == next->first) {
            size += next->second;
            free_.erase(next);
        }
        free_[start] = size;
    }

    bool AllFree() const { return free_.size() == 1 && free_.begin()->second == size_; }

private:
    uint64_t size_ = 0;
    std::map<uint64_t, uint64_t> free_;  // offset to size
};

// presents unused before a lost target or resolve is freed
constexpr uint64_t kKeptUnused = 240;

// a later resolve took some of its memory
template <class Resolves, class Resolved>
bool Overwritten(const Resolves& resolves, uint32_t base, const Resolved& r) {
    uint64_t first = base & (mem::kPhysicalSize - 1);
    return std::any_of(resolves.begin(), resolves.end(), [&](const auto& entry) {
        const Resolved& later = entry.second;
        uint64_t start = uint32_t(entry.first) & (mem::kPhysicalSize - 1);
        return later.written > r.written && start < first + r.guest_bytes && first < start + later.guest_bytes;
    });
}

// another target was drawn over its EDRAM since
template <class Targets, class Target, class Tiles>
bool DrawnOver(const Targets& targets, const Target& t, Tiles tiles) {
    uint32_t first = t.surface.base;
    uint32_t last = first + tiles(t);
    return std::any_of(targets.begin(), targets.end(), [&](const auto& entry) {
        const Target& later = entry.second;
        uint32_t start = later.surface.base;
        return later.used > t.used && start < last && first < start + tiles(later);
    });
}

// unused textures kept, in guest bytes
constexpr uint64_t kUnusedTextureBytes = 128ull << 20;

// longest unused go first; true when any went
template <class Textures, class Bytes, class LetGo>
bool ReleaseTextures(Textures& textures, uint64_t presents, Bytes size_of, LetGo let_go) {
    std::vector<typename Textures::iterator> unused;
    uint64_t bytes = 0;
    for (auto it = textures.begin(); it != textures.end(); ++it) {
        if (presents - it->second.checked <= kKeptUnused) continue;
        unused.push_back(it);
        bytes += size_of(it->second);
    }
    if (bytes <= kUnusedTextureBytes) return false;
    std::sort(unused.begin(), unused.end(), [](auto a, auto b) { return a->second.checked < b->second.checked; });
    for (auto it : unused) {
        if (bytes <= kUnusedTextureBytes) break;
        bytes -= size_of(it->second);
        let_go(it->second);
        textures.erase(it);
    }
    return true;
}

}  // namespace gpu
