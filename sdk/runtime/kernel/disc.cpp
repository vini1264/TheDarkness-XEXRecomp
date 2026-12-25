#include "kernel/disc.h"

#include <algorithm>
#include <cctype>
#include <cstring>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace kernel {

namespace {

constexpr uint32_t kSector = 2048;
// past the video partition on full dumps
constexpr uint64_t kPartitions[] = {0, 0xFD90000, 0x2080000};
constexpr uint32_t kVolume = 32 * kSector;
constexpr uint32_t kVolumeRootSector = 0x14;
constexpr uint32_t kVolumeRootSize = 0x18;
constexpr uint32_t kVolumeTime = 0x1C;
constexpr uint32_t kVolumeMagicEnd = 0x7EC;
constexpr char kMagic[] = "MICROSOFT*XBOX*MEDIA";
constexpr size_t kMagicSize = sizeof(kMagic) - 1;
// folder: binary tree of entries
constexpr uint32_t kEntryHead = 0xE;
constexpr uint8_t kFolder = 0x10;
constexpr uint32_t kMaxTable = 16 << 20;

std::unique_ptr<Disc> g_mounted;

bool SameName(std::string_view a, std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::toupper(uint8_t(x)) == std::toupper(uint8_t(y));
           });
}

std::string Upper(std::string s) {
    for (char& c : s) c = char(std::toupper(uint8_t(c)));
    return s;
}

void SortByName(std::vector<Disc::Entry>& entries) {
    std::sort(entries.begin(), entries.end(),
              [](const Disc::Entry& a, const Disc::Entry& b) { return Upper(a.name) < Upper(b.name); });
}

}  // namespace

Disc::~Disc() {
    if (file_ == -1) return;
    CloseHandle(HANDLE(file_));
}

// positional reads, so threads don't queue
uint32_t Disc::ReadAt(uint64_t at, void* out, uint32_t len) const {
    thread_local HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    OVERLAPPED o{};
    o.Offset = DWORD(at);
    o.OffsetHigh = DWORD(at >> 32);
    o.hEvent = event;
    DWORD got = 0;
    if (!ReadFile(HANDLE(file_), out, len, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) return 0;
    if (!GetOverlappedResult(HANDLE(file_), &o, &got, TRUE)) return 0;
    return got;
}

bool Disc::Open(const std::filesystem::path& path, std::string& error) {
    path_ = path;
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED,
                           nullptr);
    file_ = h == INVALID_HANDLE_VALUE ? -1 : intptr_t(h);
    if (file_ == -1) {
        error = "cannot open the file";
        return false;
    }
    uint8_t magic[4];
    if (ReadAt(0, magic, 4) == 4 && xex::IsPackage(magic, 4)) return OpenPackage(error);
    for (uint64_t base : kPartitions) {
        uint8_t volume[kSector];
        if (ReadAt(base + kVolume, volume, kSector) != kSector) continue;
        bool magic = !std::memcmp(volume, kMagic, kMagicSize);
        if (!magic || std::memcmp(volume + kVolumeMagicEnd, kMagic, kMagicSize)) continue;
        base_ = base;
        uint32_t sector;
        uint32_t size;
        std::memcpy(&sector, volume + kVolumeRootSector, 4);
        std::memcpy(&size, volume + kVolumeRootSize, 4);
        std::memcpy(&time_, volume + kVolumeTime, 8);
        root_ = {{}, base + uint64_t(sector) * kSector, size, true, {}};
        if (!ReadDir(root_, 0)) {
            error = "its folders cannot be read";
            return false;
        }
        return true;
    }
    error = "no Xbox 360 disc image";
    return false;
}

bool Disc::OpenPackage(std::string& error) {
    package_ = std::make_unique<xex::PackageReader>();
    auto read = [this](uint64_t at, void* out, uint32_t len) { return ReadAt(at, out, len); };
    if (!package_->Open(read, error)) return false;
    GetFileTime(HANDLE(file_), nullptr, nullptr, reinterpret_cast<FILETIME*>(&time_));
    root_.dir = true;
    AddPackageFolder(root_, xex::PackageReader::kRoot);
    return true;
}

void Disc::AddPackageFolder(Entry& dir, uint16_t index) {
    for (size_t i = 0; i < package_->entries.size(); i++) {
        const xex::PackageReader::Entry& e = package_->entries[i];
        if (e.parent != index) continue;
        dir.children.push_back({e.name, e.at, e.size, e.folder, {}});
        if (e.folder) AddPackageFolder(dir.children.back(), uint16_t(i));
    }
    SortByName(dir.children);
}

bool Disc::ReadDir(Entry& dir, int depth) {
    if (!dir.size) return true;
    if (depth > 32 || dir.size > kMaxTable) return false;
    std::vector<uint8_t> table(dir.size);
    if (ReadAt(dir.offset, table.data(), dir.size) != dir.size) return false;
    std::vector<bool> seen(dir.size / 4 + 1);
    std::vector<uint32_t> todo{0};
    while (!todo.empty()) {
        uint32_t at = todo.back();
        todo.pop_back();
        if (at + kEntryHead > dir.size || seen[at / 4]) continue;
        seen[at / 4] = true;
        uint16_t left;
        uint16_t right;
        uint32_t sector;
        uint32_t size;
        std::memcpy(&left, &table[at], 2);
        std::memcpy(&right, &table[at + 2], 2);
        if (left == 0xFFFF) continue;
        std::memcpy(&sector, &table[at + 4], 4);
        std::memcpy(&size, &table[at + 8], 4);
        uint8_t attributes = table[at + 0xC];
        uint8_t length = table[at + 0xD];
        if (at + kEntryHead + length > dir.size) continue;
        if (left) todo.push_back(uint32_t(left) * 4);
        if (right) todo.push_back(uint32_t(right) * 4);
        dir.children.push_back({std::string(reinterpret_cast<const char*>(&table[at + kEntryHead]), length),
                                base_ + uint64_t(sector) * kSector, size, (attributes & kFolder) != 0, {}});
    }
    SortByName(dir.children);
    for (Entry& child : dir.children)
        if (child.dir && !ReadDir(child, depth + 1)) return false;
    return true;
}

const Disc::Entry* Disc::Find(const std::vector<std::string>& parts) const {
    std::vector<const Entry*> path{&root_};
    for (const std::string& part : parts) {
        if (part.empty() || part == ".") continue;
        if (part == "..") {
            if (path.size() > 1) path.pop_back();
            continue;
        }
        const Entry* dir = path.back();
        auto named = [&](const Entry& e) { return SameName(e.name, part); };
        auto it = std::find_if(dir->children.begin(), dir->children.end(), named);
        if (it == dir->children.end()) return nullptr;
        path.push_back(&*it);
    }
    return path.back();
}

const Disc::Entry* Disc::Find(std::string_view path) const {
    std::vector<std::string> parts;
    size_t s = 0;
    while (s <= path.size()) {
        size_t e = std::min(path.find('\\', s), path.size());
        parts.emplace_back(path.substr(s, e - s));
        s = e + 1;
    }
    return Find(parts);
}

uint32_t Disc::Read(const Entry& file, uint64_t pos, void* out, uint32_t len) const {
    if (file.dir || pos >= file.size) return 0;
    len = uint32_t(std::min<uint64_t>(len, file.size - pos));
    return package_ ? package_->Read(file.offset + pos, out, len) : ReadAt(file.offset + pos, out, len);
}

bool Disc::Load(std::string_view path, std::vector<uint8_t>& out) const {
    const Entry* e = Find(path);
    if (!e || e->dir) return false;
    out.resize(e->size);
    return Read(*e, 0, out.data(), e->size) == e->size;
}

void MountDisc(std::unique_ptr<Disc> disc) { g_mounted = std::move(disc); }

const Disc* MountedDisc() { return g_mounted.get(); }

}  // namespace kernel
