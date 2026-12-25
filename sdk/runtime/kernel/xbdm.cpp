#include <cstring>

#include "core/log.h"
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

// (prefix, processor)
XBDM_EXPORT(0x1E, DmRegisterCommandProcessor) { return kNoError; }

// (mode): what a crash writes for the debugger
XBDM_EXPORT(0x76, DmSetDumpMode) { return kNoError; }

// (flags): the console restarts, which ends the title
XBDM_EXPORT(0x1C, DmReboot) {
    LOGR("DmReboot(%u): the title asked to leave", a[0]);
    Shutdown(0);
}

// (thread id, DM_THREADINFOEX in out)
XBDM_EXPORT(0x59, DmGetThreadInfoEx) {
    constexpr uint32_t kInfoSize = 0x38;
    constexpr uint32_t kNoSuchThread = 0x82DA0005;
    uint32_t info = a[1];
    if (R32(info) < kInfoSize) return kFailed;
    for (const ThreadRef& t : Threads()) {
        if (t->id != a[0]) continue;
        std::memset(HostPtr(info + 4), 0, kInfoSize - 4);
        W32(info + 0x04, uint32_t(t->suspend.load()));
        W32(info + 0x08, uint32_t(t->priority.load()));
        W32(info + 0x0C, t->tls);
        W32(info + 0x14, t->stack_top);
        W32(info + 0x18, t->stack_top - t->stack_size);
        W8(info + 0x30, t->processor.load());
        return kNoError;
    }
    return kNoSuchThread;
}

// (enabled): the GPU's counters for a connected profiler
XBDM_EXPORT(0x53, DmEnableGPUCounter) { return kNoError; }

// PIX captures: none ever begins
XBDM_EXPORT(0x85, PIXBeginCapture) { return 0; }
XBDM_EXPORT(0x86, PIXCaptureGpuFrame) { return 0; }
XBDM_EXPORT(0x88, PIXEndCapture) { return 0; }

XBDM_EXPORT(0x52, DmCaptureStackBackTrace) { return kFailed; }

}  // namespace

}  // namespace kernel
