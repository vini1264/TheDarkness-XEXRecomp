#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>

#include "xam/xam.h"

namespace kernel {

using namespace xam;

namespace {

constexpr uint32_t kSignedInLocally = 1;

bool SignedIn(uint32_t user) { return user == 0; }

}  // namespace

XAM_EXPORT(0x20A, XamUserGetXUID) {
    if (!SignedIn(a[0])) return kErrorNoSuchUser;
    W64(a[2], kOfflineXuid);
    return kErrorSuccess;
}

XAM_EXPORT(0x210, XamUserGetSigninState) { return SignedIn(a[0]) ? kSignedInLocally : 0; }

// offline profile, signed in locally
XAM_EXPORT(0x227, XamUserGetSigninInfo) {
    constexpr uint32_t kNoSuchUser = 0x80070525;
    constexpr uint32_t kInfoSize = 0x28;
    constexpr uint32_t kInfoState = 0xC;
    constexpr uint32_t kInfoName = 0x18;
    constexpr uint32_t kNameChars = 16;
    if (!SignedIn(a[0])) return kNoSuchUser;
    uint32_t info = a[2];
    std::memset(HostPtr(info), 0, kInfoSize);
    W64(info, kOfflineXuid);
    W32(info + kInfoState, kSignedInLocally);
    for (uint32_t i = 0; i < kNameChars - 1 && kGamertag[i]; i++) W8(info + kInfoName + i, uint8_t(kGamertag[i]));
    return kErrorSuccess;
}

XAM_EXPORT(0x20E, XamUserGetName) {
    if (!SignedIn(a[0])) return kErrorNoSuchUser;
    uint32_t n = std::min<uint32_t>(a[2], sizeof(kGamertag));
    std::memcpy(HostPtr(a[1]), kGamertag, n);
    if (n) W8(a[1] + n - 1, 0);
    return kErrorSuccess;
}

// (picture key, title out, big tile out, small tile out)
XAM_EXPORT(0x30A, XamParseGamerTileKey) { return kErrorNotFound; }

// (type, title, 64 bit tile id, user, buffer, pitch, height, ov)
XAM_EXPORT(0x2F5, XamReadTile) { return Complete(a[7], kErrorNotFound); }

// (XUID): the console's number for the United States
XAM_EXPORT(0x218, XamUserGetOnlineCountryFromXUID) { return 103; }

// (XUID): no Live membership
XAM_EXPORT(0x217, XamUserGetMembershipTierFromXUID) { return 0; }

// (user, device type, id out): USB devices on the controller
XAM_EXPORT(0x208, XamUserGetDeviceContext) {
    if (a[2]) W32(a[2], 0);
    return kDeviceNotConnected;
}

XAM_EXPORT(0x212, XamUserCheckPrivilege) {
    if (!SignedIn(a[0])) return kErrorNoSuchUser;
    W32(a[2], 1);
    return kErrorSuccess;
}

XAM_EXPORT(0x213, XamUserAreUsersFriends) {
    if (a[3]) W32(a[3], 0);
    return Complete(a[4], kErrorSuccess);
}

namespace {

constexpr uint32_t kDetailsSize = 0x24;
constexpr uint32_t kDetailsLabel = 0x4;
constexpr uint32_t kDetailsDescription = 0x8;
constexpr uint32_t kDetailsUnachieved = 0xC;
constexpr uint32_t kDetailsImage = 0x10;
constexpr uint32_t kDetailsGamerscore = 0x14;
constexpr uint32_t kDetailsTime = 0x18;
constexpr uint32_t kDetailsFlags = 0x20;
constexpr uint32_t kAchieved = 0x20000;
// longest texts with terminators
constexpr uint32_t kTextChars = 33 + 100 + 100;
constexpr uint64_t kFiletimeAt1970 = 116444736000000000ull;
constexpr uint64_t kFiletimePerSecond = 10000000;

std::u16string Utf16(const std::string& s) {
    std::u16string out;
    for (size_t i = 0; i < s.size();) {
        uint8_t c = uint8_t(s[i]);
        uint32_t extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
        uint32_t code = extra ? c & (0x3F >> extra) : c;
        for (uint32_t k = 1; k <= extra && i + k < s.size(); k++) code = code << 6 | (uint8_t(s[i + k]) & 0x3F);
        i += extra + 1;
        if (code >= 0x10000) {
            code -= 0x10000;
            out.push_back(char16_t(0xD800 | code >> 10));
            out.push_back(char16_t(0xDC00 | (code & 0x3FF)));
        } else {
            out.push_back(char16_t(code));
        }
    }
    return out;
}

struct AchievementEnumerator : Enumerator {
    std::vector<Achievement> list;

    uint32_t Write(uint32_t buffer, uint32_t size) override {
        uint32_t count = uint32_t(std::min<size_t>(per_call, list.size() - std::min(next, list.size())));
        auto texts = [&](const Achievement& a) {
            return std::array<std::u16string, 3>{Utf16(a.name), Utf16(a.description), Utf16(a.locked_description)};
        };
        for (;; count--) {
            uint32_t need = count * kDetailsSize;
            for (uint32_t i = 0; i < count; i++)
                for (const std::u16string& t : texts(list[next + i])) need += uint32_t(t.size() + 1) * 2;
            if (need <= size) break;
        }
        uint32_t text = buffer + count * kDetailsSize;
        for (uint32_t i = 0; i < count; i++) {
            const Achievement& a = list[next++];
            uint32_t at = buffer + i * kDetailsSize;
            std::memset(HostPtr(at), 0, kDetailsSize);
            W32(at, a.id);
            const uint32_t fields[] = {kDetailsLabel, kDetailsDescription, kDetailsUnachieved};
            auto strings = texts(a);
            for (size_t f = 0; f < strings.size(); f++) {
                W32(at + fields[f], text);
                for (char16_t c : strings[f]) {
                    W16(text, uint16_t(c));
                    text += 2;
                }
                W16(text, 0);
                text += 2;
            }
            W32(at + kDetailsImage, a.image);
            W32(at + kDetailsGamerscore, a.gamerscore);
            if (a.unlocked) W64(at + kDetailsTime, kFiletimeAt1970 + a.unlocked * kFiletimePerSecond);
            W32(at + kDetailsFlags, a.flags | (a.unlocked ? kAchieved : 0));
        }
        return count;
    }
};

}  // namespace

XAM_EXPORT(0x2EE, XamUserCreateAchievementEnumerator) {
    auto e = std::make_shared<AchievementEnumerator>();
    e->list = Achievements();
    e->item_size = kDetailsSize;
    e->per_call = std::max(a[5], 1u);
    e->next = a[4];
    if (a[6]) W32(a[6], e->per_call * (kDetailsSize + kTextChars * 2));
    W32(a[7], NewEnumerator(e));
    return kErrorSuccess;
}

XAM_EXPORT(0x2F0, XamWriteGamerTile) { return Complete(a[5], kErrorSuccess); }

namespace {

// setting id: type in bits 28-31, max size in 16-27
constexpr uint32_t kTypeUnicode = 4;
constexpr uint32_t kTypeBinary = 6;
constexpr uint32_t kSettingSize = 0x28;
constexpr uint32_t kSettingSource = 0x0;
constexpr uint32_t kSettingUser = 0x8;
constexpr uint32_t kSettingId = 0x10;
constexpr uint32_t kSettingType = 0x18;
constexpr uint32_t kSettingValue = 0x20;
constexpr uint32_t kSourceNoValue = 0;
constexpr uint32_t kSourceDefault = 1;
constexpr uint32_t kSourceTitle = 2;
// vibration on by default
constexpr uint32_t kControllerVibration = 0x10040003;
constexpr uint32_t kResultHeader = 8;

uint32_t TypeOf(uint32_t id) { return id >> 28; }
uint32_t MaxSize(uint32_t id) { return (id >> 16) & 0xFFF; }
bool Pointed(uint32_t id) { return TypeOf(id) == kTypeBinary || TypeOf(id) == kTypeUnicode; }

std::mutex g_lock;
std::map<uint32_t, std::vector<uint8_t>> g_settings;
bool g_loaded = false;

std::string SettingsFile() { return DataDir() + "/profile.bin"; }

void Load() {
    if (g_loaded) return;
    g_loaded = true;
    FILE* f = std::fopen(SettingsFile().c_str(), "rb");
    if (!f) return;
    uint32_t head[2];
    while (std::fread(head, sizeof(head), 1, f) == 1) {
        std::vector<uint8_t> value(head[1]);
        if (head[1] && std::fread(value.data(), 1, head[1], f) != head[1]) break;
        g_settings[head[0]] = std::move(value);
    }
    std::fclose(f);
}

void Save() {
    FILE* f = std::fopen(SettingsFile().c_str(), "wb");
    if (!f) return;
    for (auto& [id, value] : g_settings) {
        uint32_t head[2] = {id, uint32_t(value.size())};
        std::fwrite(head, sizeof(head), 1, f);
        std::fwrite(value.data(), 1, value.size(), f);
    }
    std::fclose(f);
}

// room for the max size, as titles check
uint32_t ExtraSize(uint32_t id) { return Pointed(id) ? MaxSize(id) : 0; }

void PutSetting(uint32_t at, uint32_t user, uint32_t id, uint32_t& extra) {
    std::memset(HostPtr(at), 0, kSettingSize);
    W32(at + kSettingUser, user);
    W32(at + kSettingId, id);
    W8(at + kSettingType, uint8_t(TypeOf(id)));
    auto it = g_settings.find(id);
    if (it == g_settings.end()) {
        bool vibration = id == kControllerVibration;
        W32(at + kSettingSource, vibration ? kSourceDefault : kSourceNoValue);
        if (vibration) W32(at + kSettingValue, 1);
        return;
    }
    const std::vector<uint8_t>& value = it->second;
    W32(at + kSettingSource, kSourceTitle);
    if (!Pointed(id)) {
        std::memcpy(HostPtr(at + kSettingValue), value.data(), std::min<size_t>(value.size(), 8));
        return;
    }
    std::memcpy(HostPtr(extra), value.data(), value.size());
    W32(at + kSettingValue, uint32_t(value.size()));
    W32(at + kSettingValue + 4, extra);
    extra += uint32_t(value.size());
}

}  // namespace

XAM_EXPORT(0x219, XamUserReadProfileSettings) {
    uint32_t user = a[1];
    uint32_t count = a[4];
    uint32_t ids = a[5];
    uint32_t buffer = a[7];
    std::lock_guard<std::mutex> lock(g_lock);
    Load();
    uint32_t need = kResultHeader + count * kSettingSize;
    for (uint32_t i = 0; i < count; i++) need += ExtraSize(R32(ids + i * 4));
    if (!buffer || R32(a[6]) < need) {
        W32(a[6], need);
        return kErrorInsufficientBuffer;
    }
    uint32_t settings = buffer + kResultHeader;
    uint32_t extra = settings + count * kSettingSize;
    W32(buffer, count);
    W32(buffer + 4, settings);
    for (uint32_t i = 0; i < count; i++) PutSetting(settings + i * kSettingSize, user, R32(ids + i * 4), extra);
    return Complete(a[8], kErrorSuccess);
}

XAM_EXPORT(0x21A, XamUserWriteProfileSettings) {
    std::lock_guard<std::mutex> lock(g_lock);
    Load();
    for (uint32_t i = 0; i < a[2]; i++) {
        uint32_t at = a[3] + i * kSettingSize;
        uint32_t id = R32(at + kSettingId);
        const uint8_t* p = static_cast<const uint8_t*>(HostPtr(at + kSettingValue));
        size_t size = 8;
        if (Pointed(id)) {
            size = std::min(R32(at + kSettingValue), MaxSize(id));
            p = static_cast<const uint8_t*>(HostPtr(R32(at + kSettingValue + 4)));
        }
        g_settings[id].assign(p, p + size);
    }
    Save();
    return Complete(a[4], kErrorSuccess);
}

}  // namespace kernel
