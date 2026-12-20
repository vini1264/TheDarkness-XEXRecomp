#include "kernel/exports.h"

// No debug monitor: queries fail, walks are empty
namespace kernel {

namespace {

constexpr uint32_t kNoError = 0x02DA0000;
constexpr uint32_t kFailed = 0x82DA0000;
constexpr uint32_t kEndOfList = 0x82DA0104;

XBDM_EXPORT(0x33, DmWalkLoadedModules) { return kEndOfList; }
XBDM_EXPORT(0x4, DmCloseLoadedModules) { return kNoError; }

XBDM_EXPORT(0x34, DmWalkModuleSections) { return kEndOfList; }
XBDM_EXPORT(0x5, DmCloseModuleSections) { return kNoError; }

XBDM_EXPORT(0x1A, DmOpenPerformanceCounter) {
    if (a[1]) W32(a[1], 0);
    return kFailed;
}
XBDM_EXPORT(0x1B, DmQueryPerformanceCounterHandle) { return kFailed; }
XBDM_EXPORT(0x7, DmClosePerformanceCounter) { return kNoError; }

XBDM_EXPORT(0x11, DmGetXboxName) {
    if (a[0] && a[1] && R32(a[1])) W8(a[0], 0);
    if (a[1]) W32(a[1], 0);
    return kFailed;
}

XBDM_EXPORT(0x15, DmIsDebuggerPresent) { return 0; }

XBDM_EXPORT(0x52, DmCaptureStackBackTrace) { return kFailed; }

}  // namespace

}  // namespace kernel
