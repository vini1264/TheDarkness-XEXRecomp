#include "xex/package.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>

namespace xex {

namespace {

constexpr uint32_t kLicenses = 0x22C;
constexpr uint32_t kLicenseCount = 16;
constexpr uint32_t kLicenseSize = 0x10;
constexpr uint32_t kLicenseBits = 0x8;  // after the console or profile it is for
constexpr uint32_t kContentId = 0x32C;
constexpr uint32_t kContentIdBytes = 20;
constexpr uint32_t kHeaderSize = 0x340;
constexpr uint32_t kContentType = 0x344;
constexpr uint32_t kTitleId = 0x360;
constexpr uint32_t kVolume = 0x379;
constexpr uint32_t kDisplayName = 0x411;
constexpr uint32_t kDisplayNameBytes = 0x80;

constexpr uint32_t kBlockSeparation = 2;
constexpr uint32_t kTableBlocks = 3;
constexpr uint32_t kTableFirst = 5;
constexpr uint32_t kVolumeSize = 0x24;

constexpr uint32_t kEntrySize = 0x40;
constexpr uint32_t kEntryFlags = 0x28;
constexpr uint32_t kEntryBlocks = 0x29;
constexpr uint32_t kEntryFirst = 0x2F;
constexpr uint32_t kEntryParent = 0x32;
constexpr uint32_t kEntryBytes = 0x34;
constexpr uint8_t kNameLength = 0x3F;
constexpr uint8_t kConsecutive = 0x40;
constexpr uint8_t kFolder = 0x80;

constexpr uint32_t kBlock = 0x1000;
constexpr uint64_t kPerTable = 0xAA;
constexpr uint64_t kPerTable2 = kPerTable * kPerTable;

uint32_t Be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
uint16_t Be16(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }
uint32_t Le24(const uint8_t* p) { return uint32_t(p[2]) << 16 | uint32_t(p[1]) << 8 | p[0]; }
uint16_t Le16(const uint8_t* p) { return uint16_t(p[1] << 8 | p[0]); }

std::string Lower(std::string s) {
    for (char& c : s) c = char(std::tolower(uint8_t(c)));
    return s;
}

}  // namespace

bool IsPackage(const uint8_t* p, size_t size) {
    if (size < 4) return false;
    return !std::memcmp(p, "CON ", 4) || !std::memcmp(p, "LIVE", 4) || !std::memcmp(p, "PIRS", 4);
}

bool ReadPackageInfo(const std::filesystem::path& path, PackageInfo& info) {
    std::vector<uint8_t> header(kDisplayName + kDisplayNameBytes);
    std::ifstream f(path, std::ios::binary);
    return f.read(reinterpret_cast<char*>(header.data()), std::streamsize(header.size())) &&
           ReadPackageInfo(header, info);
}

bool ReadPackageInfo(const std::vector<uint8_t>& package, PackageInfo& info) {
    const uint8_t* h = package.data();
    if (package.size() < kDisplayName + kDisplayNameBytes || !IsPackage(h, package.size())) return false;
    info.content_type = Be32(h + kContentType);
    info.title_id = Be32(h + kTitleId);
    info.content_id.clear();
    for (uint32_t i = 0; i < kContentIdBytes; i++) {
        info.content_id += "0123456789ABCDEF"[h[kContentId + i] >> 4];
        info.content_id += "0123456789ABCDEF"[h[kContentId + i] & 15];
    }
    info.license = 0;
    for (uint32_t i = 0; i < kLicenseCount; i++) info.license |= Be32(h + kLicenses + i * kLicenseSize + kLicenseBits);
    info.display_name.clear();
    for (uint32_t i = 0; i < kDisplayNameBytes; i += 2) {
        uint16_t c = Be16(h + kDisplayName + i);
        if (!c) break;
        info.display_name += c < 0x80 ? char(c) : '?';
    }
    return true;
}

std::vector<std::filesystem::path> PackagesIn(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> packages;
    std::error_code ec;
    for (auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        uint8_t magic[4] = {};
        std::ifstream(e.path(), std::ios::binary).read(reinterpret_cast<char*>(magic), sizeof(magic));
        if (IsPackage(magic, sizeof(magic))) packages.push_back(e.path());
    }
    std::sort(packages.begin(), packages.end());
    return packages;
}

std::vector<std::filesystem::path> ArcadeGamesIn(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> found = PackagesIn(dir);
    std::error_code ec;
    for (auto& e : std::filesystem::directory_iterator(dir, ec)) {
        std::vector<std::filesystem::path> kept = PackagesIn(e.path() / "000D0000");
        found.insert(found.end(), kept.begin(), kept.end());
    }
    std::erase_if(found, [](const std::filesystem::path& path) {
        PackageInfo info;
        return !ReadPackageInfo(path, info) || info.content_type != kArcadeTitle;
    });
    return found;
}

bool ReadGameFile(const std::filesystem::path& path, std::vector<uint8_t>& out) {
    if (std::ifstream f(path, std::ios::binary); f) {
        out.assign(std::istreambuf_iterator<char>(f), {});
        return true;
    }
    for (const std::filesystem::path& game : ArcadeGamesIn(path.parent_path())) {
        std::ifstream f(game, std::ios::binary);
        PackageReader package;
        std::string error;
        auto read = [&](uint64_t at, void* to, uint32_t len) {
            f.clear();
            f.seekg(std::streamoff(at)).read(static_cast<char*>(to), len);
            return uint32_t(f.gcount());
        };
        if (!package.Open(read, error)) continue;
        for (const PackageReader::Entry& e : package.entries) {
            if (e.folder || e.parent != PackageReader::kRoot) continue;
            if (Lower(e.name) != Lower(path.filename().string())) continue;
            out.resize(e.size);
            return package.Read(e.at, out.data(), e.size) == e.size;
        }
    }
    return false;
}

// Hash tables: 0 each 170 blocks, 1 after 170, 2 after 170^2
uint64_t PackageReader::FilePosition(uint64_t block) const {
    uint64_t before = (block / kPerTable + 1) * tables_;
    if (block >= kPerTable) before += (block / kPerTable2 + 1) * tables_;
    if (block >= kPerTable2) before += tables_;
    return start_ + (block + before) * kBlock;
}

uint32_t PackageReader::Read(uint64_t at, void* out, uint32_t len) const {
    constexpr uint64_t kPiece = kPerTable * kBlock;  // between two hash tables
    uint8_t* to = static_cast<uint8_t*>(out);
    uint32_t done = 0;
    while (done < len) {
        uint64_t from = at + done;
        uint32_t want = uint32_t(std::min<uint64_t>(len - done, kPiece - from % kPiece));
        uint32_t got = source_(FilePosition(from / kBlock) + from % kBlock, to + done, want);
        done += got;
        if (got < want) break;
    }
    return done;
}

bool PackageReader::Open(Source source, std::string& error) {
    source_ = std::move(source);
    uint8_t header[kVolume + kVolumeSize];
    if (source_(0, header, sizeof(header)) != sizeof(header) || !IsPackage(header, sizeof(header))) {
        error = "not an STFS package";
        return false;
    }
    const uint8_t* volume = header + kVolume;
    title_id = Be32(header + kTitleId);
    start_ = (uint64_t(Be32(header + kHeaderSize)) + kBlock - 1) & ~uint64_t(kBlock - 1);
    tables_ = (volume[kBlockSeparation] & 1) ? 1 : 2;
    std::vector<uint8_t> table(Le16(volume + kTableBlocks) * kBlock);
    if (Read(uint64_t(Le24(volume + kTableFirst)) * kBlock, table.data(), uint32_t(table.size())) != table.size()) {
        error = "package file table is cut short";
        return false;
    }
    entries.clear();
    for (size_t o = 0; o + kEntrySize <= table.size(); o += kEntrySize) {
        const uint8_t* e = table.data() + o;
        uint8_t flags = e[kEntryFlags];
        if (!(flags & kNameLength)) break;
        Entry entry;
        entry.name.assign(reinterpret_cast<const char*>(e), flags & kNameLength);
        entry.at = uint64_t(Le24(e + kEntryFirst)) * kBlock;
        entry.size = Be32(e + kEntryBytes);
        entry.parent = Be16(e + kEntryParent);
        entry.folder = (flags & kFolder) != 0;
        if (!entry.folder && !(flags & kConsecutive)) {
            error = entry.name + " is not in consecutive blocks";
            return false;
        }
        if (!entry.folder && entry.size > uint64_t(Le24(e + kEntryBlocks)) * kBlock) {
            error = entry.name + " is cut short";
            return false;
        }
        entries.push_back(std::move(entry));
    }
    return true;
}

bool Package::Load(const std::vector<uint8_t>& file, std::string& error) {
    PackageReader reader;
    auto read = [&](uint64_t at, void* out, uint32_t len) {
        uint32_t n = uint32_t(std::min<uint64_t>(len, file.size() - std::min<uint64_t>(at, file.size())));
        std::memcpy(out, file.data() + (n ? at : 0), n);
        return n;
    };
    if (!reader.Open(read, error)) return false;
    title_id = reader.title_id;
    files.clear();
    std::vector<std::string> names;
    for (const PackageReader::Entry& e : reader.entries) {
        names.push_back(e.parent < names.size() ? names[e.parent] + "\\" + e.name : e.name);
        if (e.folder) continue;
        File f{names.back(), std::vector<uint8_t>(e.size)};
        if (reader.Read(e.at, f.data.data(), e.size) != e.size) {
            error = f.name + " is cut short";
            return false;
        }
        files.push_back(std::move(f));
    }
    return true;
}

const Package::File* Package::Find(const std::string& name) const {
    std::string want = Lower(name);
    for (const File& f : files)
        if (Lower(f.name) == want) return &f;
    return nullptr;
}

bool ApplyUpdate(const Package& update, const std::string& xex_name, Image& img, std::string& error) {
    std::string xexp = xex_name.substr(0, xex_name.rfind('.')) + ".xexp";
    const Package::File* patch = update.Find(xexp);
    if (!patch) {
        error = "the title update has no " + xexp;
        return false;
    }
    return img.Patch(patch->data, error);
}

}  // namespace xex
