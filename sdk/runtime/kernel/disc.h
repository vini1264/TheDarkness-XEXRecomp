#pragma once
// Xbox disc images (XGD2/XGD3 or game partition alone), read only
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace kernel {

class Disc {
public:
    struct Entry {
        std::string name;
        uint64_t offset = 0;
        uint32_t size = 0;
        bool dir = false;
        std::vector<Entry> children;
    };
    Disc() = default;
    Disc(const Disc&) = delete;
    Disc& operator=(const Disc&) = delete;
    ~Disc();
    // false with the reason when not an Xbox image
    bool Open(const std::filesystem::path& path, std::string& error);
    // any case; null when missing
    const Entry* Find(const std::vector<std::string>& parts) const;
    const Entry* Find(std::string_view path) const;
    // thread safe; short at the end
    uint32_t Read(const Entry& file, uint64_t pos, void* out, uint32_t len) const;
    bool Load(std::string_view path, std::vector<uint8_t>& out) const;
    uint64_t Time() const { return time_; }
    const std::filesystem::path& Path() const { return path_; }

private:
    uint32_t ReadAt(uint64_t at, void* out, uint32_t len) const;
    bool ReadDir(Entry& dir, int depth);

    intptr_t file_ = -1;
    std::filesystem::path path_;
    uint64_t base_ = 0;
    uint64_t time_ = 0;
    Entry root_;
};

// mounts game: from an image, before Boot
void MountDisc(std::unique_ptr<Disc> disc);
const Disc* MountedDisc();

}  // namespace kernel
