#include "xam/xam.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <thread>

#include "app/app.h"

namespace xam {

using namespace kernel;

namespace {

// XOVERLAPPED
constexpr uint32_t kResult = 0x0;
constexpr uint32_t kLength = 0x4;
constexpr uint32_t kEvent = 0xC;
constexpr uint32_t kRoutine = 0x10;
constexpr uint32_t kRoutineContext = 0x14;
constexpr uint32_t kExtendedError = 0x18;

}  // namespace

uint32_t Complete(uint32_t overlapped, uint32_t result, uint32_t length) {
    return Complete(overlapped, result, length, result);
}

uint32_t Complete(uint32_t overlapped, uint32_t result, uint32_t length, uint32_t extended_error) {
    if (!overlapped) return result;
    W32(overlapped + kLength, length);
    W32(overlapped + kExtendedError, extended_error);
    AtomicStore32(overlapped + kResult, result);  // last, another thread may poll it
    if (ObjectRef e = FromHandle(R32(overlapped + kEvent))) SetEvent(*e);
    if (uint32_t routine = R32(overlapped + kRoutine))
        QueueApc(*Current(), routine, result, length, R32(overlapped + kRoutineContext));
    return kErrorIoPending;
}

uint32_t NewEnumerator(std::shared_ptr<Enumerator> e) { return NewHandle(std::move(e)); }

uint32_t Enumerator::Write(uint32_t buffer, uint32_t size) {
    uint32_t fit = item_size ? size / item_size : 0;
    uint32_t count = uint32_t(std::min<size_t>({per_call, fit, items.size() - next}));
    for (uint32_t i = 0; i < count; i++) {
        const std::vector<uint8_t>& item = items[next++];
        std::memcpy(HostPtr(buffer + i * item_size), item.data(), item.size());
    }
    return count;
}

}  // namespace xam

namespace kernel {

using namespace xam;


XAM_EXPORT(0x250, XamEnumerate) {
    ObjectRef o = FromHandle(a[0]);
    auto* e = dynamic_cast<Enumerator*>(o.get());
    if (!e) return kInvalidHandle;
    uint32_t count = e->Write(a[2], a[3]);
    if (a[4]) W32(a[4], count);
    return Complete(a[5], count ? kErrorSuccess : kErrorNoMoreFiles, count);
}

namespace {

constexpr uint32_t kPrivateHeader = 0x18;

struct AppEnumerator : Enumerator {
    uint32_t block = 0;
    ~AppEnumerator() override {
        if (block) mem::FreeSystem(block);
    }
};

}  // namespace

XAM_EXPORT(0x24E, XamCreateEnumeratorHandle) {
    LOGR("XamCreateEnumeratorHandle app %08X message %08X", a[1], a[2]);
    auto e = std::make_shared<AppEnumerator>();
    e->item_size = std::max(a[4], 1u);
    e->block = mem::AllocSystem(kPrivateHeader + a[4]);
    if (!e->block) return kNoMemory;
    std::memset(HostPtr(e->block), 0, kPrivateHeader + a[4]);
    if (a[1] == kAppMusicPlayer) ListUserPlaylists(*e, a[5]);
    W32(a[7], NewEnumerator(e));
    return kErrorSuccess;
}

XAM_EXPORT(0x24F, XamGetPrivateEnumStructureFromHandle) {
    ObjectRef o = FromHandle(a[0]);
    auto* e = dynamic_cast<AppEnumerator*>(o.get());
    if (!e) return kInvalidHandle;
    W32(a[1], e->block);
    return kErrorSuccess;
}


namespace {

constexpr uint32_t kSmallAlloc = 0x10000;

bool InSystemPool(uint32_t va) { return va >= mem::kSystemBase && va < mem::kSystemEnd; }

}  // namespace

XAM_EXPORT(0x1EA, XamAlloc) {
    uint32_t size = std::max(a[1], 1u);
    uint32_t address = 0;
    if (size <= kSmallAlloc) {
        address = mem::AllocSystem(size, 16);
    } else {
        uint32_t region = size;
        if (mem::AllocateVirtual(address, region, mem::kMemCommit | mem::kMemReserve, 4)) address = 0;
    }
    W32(a[2], address);
    if (!address) return kNoMemory;
    return kErrorSuccess;
}

XAM_EXPORT(0x1EC, XamFree) {
    uint32_t va = a[0];
    if (InSystemPool(va)) {
        mem::FreeSystem(va);
        return kErrorSuccess;
    }
    uint32_t size = 0;
    mem::FreeVirtual(va, size, mem::kMemRelease);
    return kErrorSuccess;
}

// app messages: music player handled, others end at once

namespace {

void ReportMessage(uint32_t app, uint32_t message) {
    static std::mutex lock;
    static std::set<uint64_t> seen;
    std::lock_guard<std::mutex> guard(lock);
    bool first = seen.insert(uint64_t(app) << 32 | message).second;
    if (first) LOGR("XMsg app %08X message %08X answered empty", app, message);
}

}  // namespace

constexpr uint32_t kMsgInviteAccepted = 0x58023;
constexpr uint32_t kHresultFail = 0x80004005;

XAM_EXPORT(0x1F4, XMsgInProcessCall) {
    if (a[1] == kMsgInviteAccepted) return kHresultFail;
    uint32_t result = kErrorSuccess;
    if (MusicMessage(a[1], a[2], result)) return result;
    ReportMessage(a[0], a[1]);
    return kErrorSuccess;
}

XAM_EXPORT(0x1F7, XMsgStartIORequest) {
    uint32_t result = kErrorSuccess;
    if (StatsMessage(a[1], a[3], result)) return Complete(a[2], result);
    if (AchievementsMessage(a[1], a[3], result)) return Complete(a[2], result);
    if (MusicMessage(a[1], a[3], result)) return Complete(a[2], result);
    ReportMessage(a[0], a[1]);
    if (a[3]) std::memset(HostPtr(a[3]), 0, a[4]);
    return Complete(a[2], kErrorSuccess);
}

XAM_EXPORT(0x1F8, XMsgCancelIORequest) { return kErrorSuccess; }

// (overlapped, result, extended error, length)
XAM_EXPORT(0x1F5, XMsgCompleteIORequest) {
    Complete(a[0], a[1], a[3], a[2]);
    RunApcs(*Current());  // the task ends before it would wait
    return kErrorSuccess;
}

// (overlapped, length out, wait)
XAM_EXPORT(0x1FB, XamGetOverlappedResult) {
    uint32_t overlapped = a[0];
    ObjectRef event = FromHandle(R32(overlapped + xam::kEvent));
    while (R32(overlapped + xam::kResult) == kErrorIoPending) {
        if (!a[2]) return kErrorIoIncomplete;
        if (event) Wait({event}, false, INT64_MAX, false);
        else std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (a[1]) W32(a[1], R32(overlapped + xam::kLength));
    return R32(overlapped + xam::kResult);
}

XAM_EXPORT(0x1FC, XMsgStartIORequestEx) {
    uint32_t result = kErrorSuccess;
    if (MusicMessage(a[1], a[3], result)) return Complete(a[2], result);
    ReportMessage(a[0], a[1]);
    if (a[3]) std::memset(HostPtr(a[3]), 0, a[4]);
    return Complete(a[2], kErrorSuccess);
}

// tasks, each on its own thread

// (routine, context, attributes, handle out)
XAM_EXPORT(0x1AF, XamTaskSchedule) {
    ThreadStart start;
    start.stack_size = LoadedImage().stack_size;
    start.start_routine = a[0];
    start.start_context = a[1];
    ThreadRef t = CreateThread(start);
    if (a[3]) W32(a[3], NewHandle(t));
    StartThread(t);
    return kErrorSuccess;
}

XAM_EXPORT(0x1B1, XamTaskCloseHandle) { return CloseHandle(a[0]) ? uint32_t(kErrorSuccess) : uint32_t(kInvalidHandle); }

// the system never asks a task to stop
XAM_EXPORT(0x1B3, XamTaskShouldExit) { return 0; }


// (mode): when downloads may run beside the title, there are none
XAM_EXPORT(0x9C4, XamBackgroundDownloadSetMode) { return kErrorSuccess; }

XAM_EXPORT(0x497, XamIsNuiUIActive) { return 0; }

// (index, text, flags): the title's entry in the guide
XAM_EXPORT(0x1D8, XamCustomSetAction) { return kErrorSuccess; }

// (user out, index out, XUID out): whether one was picked
XAM_EXPORT(0x1D9, XamCustomGetLastActionPress) { return 0; }

XAM_EXPORT(0x280, XamGetExecutionId) {
    constexpr uint32_t kExecutionInfo = 0x00040006;
    uint32_t info = XexHeaderField(kExecutionInfo);
    W32(a[0], info);
    return info ? kErrorSuccess : kErrorNotFound;
}

XAM_EXPORT(0x282, XamGetSystemVersion) { return 0x20449700; }

XAM_EXPORT(0xAE7, AdCacheOpen) { return kNoSuchFile; }

XAM_EXPORT(0x3CD, XGetLanguage) { return app::BootLanguage(); }
XAM_EXPORT(0x3CC, XGetGameRegion) { return 0xFF; }
XAM_EXPORT(0x3CB, XGetAVPack) { return 1; }

XAM_EXPORT(0x3D1, XGetVideoMode) {
    constexpr uint32_t kNtsc = 1;
    float refresh = 60.0f;
    uint32_t bits;
    std::memcpy(&bits, &refresh, 4);
    uint32_t m = a[0];
    W32(m, 1280);
    W32(m + 4, 720);
    W32(m + 8, 0);
    W32(m + 0xC, 1);
    W32(m + 0x10, 1);
    W32(m + 0x14, bits);
    W32(m + 0x18, kNtsc);
    return 0;
}

XAM_EXPORT(0x1A1, XamResetInactivity) { return kErrorSuccess; }

// (type, enabled): the display turning off here
XAM_EXPORT(0x1A0, XamEnableInactivityProcessing) {
    SetThreadExecutionState(a[1] ? ES_CONTINUOUS : ES_CONTINUOUS | ES_DISPLAY_REQUIRED);
    return kErrorSuccess;
}

// launch data survives image switches

namespace {

std::mutex g_launch_lock;
std::vector<uint8_t> g_launch_data;
bool g_launch_read = false;

std::filesystem::path LaunchFile() {
    std::string suffix = app::Instance() ? std::to_string(app::Instance()) : std::string();
    return app::ExeDir() / ("launch" + suffix + ".bin");
}

std::vector<uint8_t>& LaunchData() {
    if (g_launch_read) return g_launch_data;
    g_launch_read = true;
    std::ifstream f(LaunchFile(), std::ios::binary);
    if (f) g_launch_data.assign(std::istreambuf_iterator<char>(f), {});
    f.close();
    std::error_code ec;
    std::filesystem::remove(LaunchFile(), ec);
    return g_launch_data;
}

std::string Lower(std::string s) {
    for (char& c : s) c = char(std::tolower(uint8_t(c)));
    return s;
}

// null when none
const char* ExeFor(const std::string& path) {
    std::string name = Lower(path.substr(path.find_last_of("\\/:") + 1));
    for (const auto& [xex, exe] : app::kGame.images) {
        if (Lower(xex) == name) return exe;
    }
    return nullptr;
}

}  // namespace

XAM_EXPORT(0x1A6, XamLoaderSetLaunchData) {
    std::lock_guard<std::mutex> lock(g_launch_lock);
    auto* p = static_cast<const uint8_t*>(HostPtr(a[0]));
    LaunchData().assign(p, p + a[1]);
    return kErrorSuccess;
}

XAM_EXPORT(0x1A7, XamLoaderGetLaunchDataSize) {
    std::lock_guard<std::mutex> lock(g_launch_lock);
    if (LaunchData().empty()) return kErrorNotFound;
    W32(a[0], uint32_t(LaunchData().size()));
    return kErrorSuccess;
}

XAM_EXPORT(0x1A8, XamLoaderGetLaunchData) {
    std::lock_guard<std::mutex> lock(g_launch_lock);
    if (LaunchData().empty()) return kErrorNotFound;
    std::memcpy(HostPtr(a[0]), LaunchData().data(), std::min<size_t>(a[1], LaunchData().size()));
    return kErrorSuccess;
}

// empty path is the dashboard
XAM_EXPORT(0x1A4, XamLoaderLaunchTitle) {
    std::string path = a[0] ? ReadCString(a[0]) : std::string();
    if (path.empty()) {
        LOGR("XamLoaderLaunchTitle: the dashboard, exiting");
        Shutdown(0);
    }
    const char* exe = ExeFor(path);
    bool runs = ExecutableExists(exe);
    {
        std::lock_guard<std::mutex> lock(g_launch_lock);
        if (runs) {
            std::ofstream f(LaunchFile(), std::ios::binary);
            f.write(reinterpret_cast<const char*>(LaunchData().data()), std::streamsize(LaunchData().size()));
        } else {
            std::error_code ec;
            std::filesystem::remove(LaunchFile(), ec);
        }
    }
    if (runs) LOGR("XamLoaderLaunchTitle %s: %s takes over", path.c_str(), exe);
    else LOGE("XamLoaderLaunchTitle %s: no executable of this game runs it, restarting this one", path.c_str());
    Relaunch(exe);
}

XAM_EXPORT(0x1A9, XamLoaderTerminateTitle) { Shutdown(0); }

// system UI: closes at once with its default answer

XAM_EXPORT(0x2BC, XamShowSigninUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2BF, XamShowFriendsUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2C6, XamShowPlayerReviewUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2C7, XamShowMarketplaceUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2D5, XamShowGamerCardUIForXUID) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2C0, XamShowMessagesUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2CC, XamShowMessageComposeUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2C5, XamShowAchievementsUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2C8, XamShowPlayersUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2CD, XamShowGameInviteUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2CE, XamShowFriendRequestUI) {
    ShowUi();
    return kErrorSuccess;
}

XAM_EXPORT(0x2C1, XamShowKeyboardUI) {
    ShowUi();
    uint32_t n = 0;
    while (a[2] && n + 1 < a[6] && R16(a[2] + n * 2)) {
        W16(a[5] + n * 2, R16(a[2] + n * 2));
        n++;
    }
    if (a[6]) W16(a[5] + n * 2, 0);
    return Complete(a[7], kErrorSuccess);
}

XAM_EXPORT(0x2CB, XamShowDeviceSelectorUI) {
    constexpr uint32_t kHardDisk = 1;
    ShowUi();
    W32(a[4], kHardDisk);
    return Complete(a[5], kErrorSuccess);
}

namespace {

std::string ReadWideText(uint32_t va) {
    std::string s;
    for (uint32_t i = 0; va && i < 1024; i++) {
        uint16_t c = R16(va + i * 2);
        if (!c) break;
        s += c < 0x80 ? char(c) : '?';
    }
    return s;
}

uint32_t AnswerMessageBox(const Args& a) {
    LOGR("message box: %s: %s, answered with button %u", ReadWideText(a[1]).c_str(), ReadWideText(a[2]).c_str(), a[5]);
    ShowUi();
    W32(a[7], a[5]);
    return Complete(a[8], kErrorSuccess);
}

}  // namespace

XAM_EXPORT(0x2CA, XamShowMessageBoxUI) { return AnswerMessageBox(a); }
XAM_EXPORT(0x2DC, XamShowMessageBoxUIEx) { return AnswerMessageBox(a); }

XAM_EXPORT(0x2D9, XamShowDirtyDiscErrorUI) {
    LOGE("the title reported a disc read error");
    Shutdown(1);
}


XAM_EXPORT(0x316, XamSessionCreateHandle) {
    auto o = std::make_shared<Object>(ObjType::Other);
    Bind(o, mem::AllocSystem(16));
    W32(a[0], NewHandle(o));
    return kErrorSuccess;
}

XAM_EXPORT(0x317, XamSessionRefObjByHandle) {
    ObjectRef o = FromHandle(a[0]);
    if (!o) return kInvalidHandle;
    W32(a[1], o->guest);
    return kErrorSuccess;
}

}  // namespace kernel
