#pragma once
// XGD2 and XGD3 disc images, or an arcade package
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "xex/package.h"

namespace kernel {

class Disc {
public:
    struct Entry {
        std::string name;
        uint64_t offset = 0;  // a folder's: its entry table
        uint32_t size = 0;
        bool dir = false;
        std::vector<Entry> children;
    };
    Disc() = default;
    Disc(const Disc&) = delete;
    Disc& operator=(const Disc&) = delete;
    ~Disc();
    // false with the reason when the file is no Xbox disc image or package
    bool Open(const std::filesystem::path& path, std::string& error);
    // any case; null when missing
    const Entry* Find(const std::vector<std::string>& parts) const;
    const Entry* Find(std::string_view path) const;
    // thread safe; short at the end
    uint32_t Read(const Entry& file, uint64_t pos, void* out, uint32_t len) const;
    bool Load(std::string_view path, std::vector<uint8_t>& out) const;
    uint64_t Time() const { return time_; }  // the volume's FILETIME, the only time a disc keeps
    const std::filesystem::path& Path() const { return path_; }

private:
    uint32_t ReadAt(uint64_t at, void* out, uint32_t len) const;
    bool ReadDir(Entry& dir, int depth);
    bool OpenPackage(std::string& error);
    void AddPackageFolder(Entry& dir, uint16_t index);

    intptr_t file_ = -1;
    std::filesystem::path path_;
    uint64_t base_ = 0;
    std::unique_ptr<xex::PackageReader> package_;  // null on a disc image
    uint64_t time_ = 0;
    Entry root_;
};

// mounts game: from an image, before Boot
void MountDisc(std::unique_ptr<Disc> disc);
const Disc* MountedDisc();

}  // namespace kernel
