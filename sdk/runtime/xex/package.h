#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "xex/xex.h"

namespace xex {

// STFS package (CON/LIVE/PIRS); consecutive-block layout only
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

struct PackageInfo {
    uint32_t content_type = 0;
    uint32_t title_id = 0;
    std::string content_id;  // install name
    std::string display_name;
};

bool IsPackage(const uint8_t* p, size_t size);
bool ReadPackageInfo(const std::filesystem::path& path, PackageInfo& info);
std::vector<std::filesystem::path> PackagesIn(const std::filesystem::path& dir);

// applies the update's .xexp
bool ApplyUpdate(const Package& update, const std::string& xex_name, Image& img, std::string& error);

}  // namespace xex
