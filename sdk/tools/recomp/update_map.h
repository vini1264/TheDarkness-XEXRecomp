#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

#include "analysis.h"
#include "xex/xex.h"

// Maps a title update's moved code and data to the base image
class UpdateMap {
public:
    UpdateMap(const xex::Image& base, const xex::Image& updated);

    std::optional<uint32_t> Code(uint32_t va) const;
    std::optional<uint32_t> BaseCode(uint32_t va) const;
    std::optional<uint32_t> Data(uint32_t va) const;
    void Set(uint32_t base, uint32_t updated);

private:
    struct Words {
        std::vector<uint32_t> va;
        std::vector<uint32_t> word;
        std::vector<uint32_t> formed;
        std::vector<uint32_t> branch;
    };

    Words a_;
    Words b_;
    std::vector<int32_t> link_;   // -1 none
    std::vector<int32_t> blink_;
    std::map<uint32_t, uint32_t> data_;
    std::unordered_map<uint32_t, uint32_t> calls_;
    std::unordered_map<uint32_t, uint32_t> calls_back_;
    std::unordered_map<uint32_t, uint32_t> manual_;
    std::unordered_map<uint32_t, uint32_t> manual_back_;

    void Match(size_t a0, size_t a1, size_t b0, size_t b1, int depth);
    void DropShortRuns();
    void SplitAtEntries(const xex::Image& base);
    void MatchMoved();
    void Grow();
    void Link(size_t a, size_t b);
    void PairData();
    void PairCalls();
};

// false after listing the unmatched ones
bool Translate(const Config& base, const xex::Image& img, const UpdateMap& map, Config& out);
