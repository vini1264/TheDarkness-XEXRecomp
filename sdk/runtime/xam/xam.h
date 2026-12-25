#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "kernel/exports.h"

// Shared XAM helpers
namespace xam {

enum : uint32_t {
    kErrorSuccess = 0,
    kErrorPathNotFound = 3,
    kErrorNoMoreFiles = 18,
    kErrorFileExists = 80,
    kErrorInvalidParameter = 87,
    kErrorInsufficientBuffer = 122,
    kErrorAlreadyExists = 183,
    kErrorIoIncomplete = 996,
    kErrorIoPending = 997,
    kErrorDeviceNotConnected = 1167,
    kErrorNotFound = 1168,
    kErrorNoSuchUser = 1317,
    kErrorFunctionFailed = 1627,
    kErrorEmpty = 4306,
};

enum : uint32_t {
    kNotifyUi = 0x09,
    kNotifySigninChanged = 0x0A,
    kNotifyStorageDevicesChanged = 0x0B,
};

constexpr uint32_t kUserIndexNone = 0xFF;
constexpr uint64_t kOfflineXuid = 0xE000000000000001ull;
inline constexpr char kGamertag[] = "Player";

// XOVERLAPPED completes before returning ERROR_IO_PENDING
uint32_t Complete(uint32_t overlapped, uint32_t result, uint32_t length = 0);
uint32_t Complete(uint32_t overlapped, uint32_t result, uint32_t length, uint32_t extended_error);

struct Enumerator : kernel::Object {
    uint32_t item_size = 0;
    uint32_t per_call = 1;
    std::vector<std::vector<uint8_t>> items;
    size_t next = 0;
    Enumerator() : kernel::Object(kernel::ObjType::Other) {}
    virtual uint32_t Write(uint32_t buffer, uint32_t size);
};
uint32_t NewEnumerator(std::shared_ptr<Enumerator> e);

void ShowUi();
void Notify(uint32_t id, uint32_t param);

// before another executable takes over
void CloseSockets();
bool InNetSession();

void MountContent(uint32_t type, const std::string& host);
// installs DLC packages from dir
void InstallContent(const std::string& dir);
// the full version when there is no package
void ReadLicense(const std::string& dir);
void SplitContent(uint32_t type, const std::string& prefix, const std::string& host);

constexpr uint32_t kAppMusicPlayer = 0xFA;
bool MusicMessage(uint32_t message, uint32_t block, uint32_t& result);
void ListUserPlaylists(Enumerator& e, uint32_t count);

bool StatsMessage(uint32_t message, uint32_t args, uint32_t& result);
// empty = stats.bin beside the profile
void UseStatsFile(const std::string& path);

struct Achievement {
    uint16_t id = 0;
    uint16_t gamerscore = 0;
    uint32_t image = 0;
    uint32_t flags = 0;
    std::string name;
    std::string description;
    std::string locked_description;
    uint64_t unlocked = 0;  // 0 while locked
};
bool AchievementsMessage(uint32_t message, uint32_t args, uint32_t& result);
// UTF-8 (app::Language), English as fallback
std::vector<Achievement> Achievements(uint32_t language = 1);
std::vector<uint8_t> AchievementImage(uint32_t image);
std::vector<uint16_t> TakeUnlocked();
void ResetAchievements();
// empty = achievements.bin beside the profile
void UseAchievementsFile(const std::string& path);

}  // namespace xam
