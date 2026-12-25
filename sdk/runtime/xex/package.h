#pragma once
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "xex/xex.h"

namespace xex {

// STFS packages (CON, LIVE, PIRS), read only layout

// a package's files, read from it as they are wanted
class PackageReader {
public:
    static constexpr uint16_t kRoot = 0xFFFF;
    struct Entry {
        std::string name;
        uint64_t at = 0;  // without the hash tables
        uint32_t size = 0;
        uint16_t parent = kRoot;  // its folder's place in entries
        bool folder = false;
    };
    // the bytes read from a position in the package file
    using Source = std::function<uint32_t(uint64_t at, void* out, uint32_t len)>;

    bool Open(Source source, std::string& error);
    uint32_t Read(uint64_t at, void* out, uint32_t len) const;  // from the package's data, short at the file's end

    uint32_t title_id = 0;
    std::vector<Entry> entries;

private:
    uint64_t FilePosition(uint64_t block) const;

    Source source_;
    uint64_t start_ = 0;   // of the first hash table
    uint64_t tables_ = 1;  // copies of each hash table
};

// a whole package in memory
struct Package {
    struct File {
        std::string name;
        std::vector<uint8_t> data;
    };
    uint32_t title_id = 0;
    std::vector<File> files;

    bool Load(const std::vector<uint8_t>& file, std::string& error);
    const File* Find(const std::string& name) const;
};

constexpr uint32_t kMarketplaceContent = 0x2;
constexpr uint32_t kInstallerContent = 0xB0000;
constexpr uint32_t kArcadeTitle = 0xD0000;  // an Xbox Live Arcade game

struct PackageInfo {
    uint32_t content_type = 0;
    uint32_t title_id = 0;
    std::string content_id;    // install name
    std::string display_name;
    uint32_t license = 0;      // the bits its licences give, 1 the full version; none on a trial
};

bool IsPackage(const uint8_t* p, size_t size);
bool ReadPackageInfo(const std::filesystem::path& path, PackageInfo& info);
bool ReadPackageInfo(const std::vector<uint8_t>& package, PackageInfo& info);
std::vector<std::filesystem::path> PackagesIn(const std::filesystem::path& dir);
// in dir and in <title id>\000D0000
std::vector<std::filesystem::path> ArcadeGamesIn(const std::filesystem::path& dir);
// falls back to an arcade package in its folder
bool ReadGameFile(const std::filesystem::path& path, std::vector<uint8_t>& out);

// applies the update's .xexp
bool ApplyUpdate(const Package& update, const std::string& xex_name, Image& img, std::string& error);

}  // namespace xex
