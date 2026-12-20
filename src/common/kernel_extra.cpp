// Exports the runtime lacks
#include <algorithm>
#include <cctype>
#include <cstring>

#include "kernel/crypto.h"
#include "kernel/exports.h"

namespace kernel {

namespace {
constexpr uint32_t kConsoleSignatureSize = 0x228;
}

KERNEL_EXPORT(0x132, RtlLowerChar) { return uint64_t(int8_t(std::tolower(uint8_t(a[0])))); }

KERNEL_EXPORT(0x3B, IoDismountVolume) { return kSuccess; }
KERNEL_EXPORT(0x3C, IoDismountVolumeByFileHandle) { return kSuccess; }

// SHA-1 of up to three pieces, truncated to the digest size
KERNEL_EXPORT(0x192, XeCryptSha) {
    alignas(8) uint8_t sha[128];
    crypto::ShaInit(sha);
    for (uint32_t i = 0; i < 6; i += 2)
        if (a[i] && a[i + 1]) crypto::ShaUpdate(sha, static_cast<const uint8_t*>(HostPtr(a[i])), a[i + 1]);
    uint8_t digest[20];
    crypto::ShaFinal(sha, digest);
    if (a[6]) std::memcpy(HostPtr(a[6]), digest, std::min<uint32_t>(a[7], sizeof(digest)));
    return 0;
}

// XAudio render driver: unused since XAudio is replaced at its API
KERNEL_EXPORT(0x1F3, XAudioRegisterRenderDriverClient) {
    if (a[1]) W32(a[1], 0x41550000);
    return kSuccess;
}
KERNEL_EXPORT(0x1F4, XAudioUnregisterRenderDriverClient) { return kSuccess; }
KERNEL_EXPORT(0x1F5, XAudioSubmitRenderDriverFrame) { return kSuccess; }
KERNEL_EXPORT(0x1F7, XAudioGetVoiceCategoryVolumeChangeMask) {
    if (a[1]) W32(a[1], 0);
    return kSuccess;
}
KERNEL_EXPORT(0x1F8, XAudioGetVoiceCategoryVolume) {
    if (a[1]) W32(a[1], 0x3F800000);  // 1.0f
    return kSuccess;
}

// No console keys: zero signatures that always verify
KERNEL_EXPORT(0x256, XeKeysConsolePrivateKeySign) {
    if (a[1]) std::memset(HostPtr(a[1]), 0, kConsoleSignatureSize);
    return 1;
}
KERNEL_EXPORT(0x257, XeKeysConsoleSignatureVerification) {
    if (a[2]) W32(a[2], 1);
    return 1;
}

// Content is host folders, so no STFS devices.
KERNEL_EXPORT(0x259, StfsCreateDevice) { return kUnsuccessful; }
KERNEL_EXPORT(0x25A, StfsControlDevice) { return kUnsuccessful; }

XAM_EXPORT(0x23, NetDll_WSAEventSelect) { return 0; }

XAM_EXPORT(0x1AF, XamTaskSchedule) {
    ThreadStart start;
    start.stack_size = 64 * 1024;
    start.start_routine = a[0];
    start.start_context = a[1];
    ThreadRef t = CreateThread(start);
    if (a[3]) W32(a[3], NewHandle(t));
    StartThread(t);
    return kSuccess;
}
XAM_EXPORT(0x1B1, XamTaskCloseHandle) { return CloseHandle(a[0]) ? kSuccess : kInvalidHandle; }
XAM_EXPORT(0x1B3, XamTaskShouldExit) { return 0; }

XAM_EXPORT(0x2C5, XamShowAchievementsUI) { return 0; }
XAM_EXPORT(0x2CE, XamShowFriendRequestUI) { return 0; }

}  // namespace kernel
