#include "cpu/resume.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "cpu/ppc_ops.h"
#include "kernel/kernel.h"

namespace {

struct Landing {
    PPCContext* ctx;
    PPCContext regs;
    CONTEXT host;
};
thread_local Landing t_landing;

struct HostFrame {
    void* frame = nullptr;
    CONTEXT caller = {};  // the registers once it returned
};

// the wanted frame counted from the innermost
int FindFrames(const PPCResumePoint& point, int wanted, HostFrame& found) {
    CONTEXT c;
    RtlCaptureContext(&c);
    int count = 0;
    while (c.Rip) {
        DWORD64 image = 0;
        PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(c.Rip, &image, nullptr);
        if (!entry) {  // a leaf: the return address alone
            c.Rip = *reinterpret_cast<DWORD64*>(c.Rsp);
            c.Rsp += 8;
            continue;
        }
        auto* start = reinterpret_cast<PPCFunc*>(image + entry->BeginAddress);
        void* handler_data = nullptr;
        DWORD64 frame = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, c.Rip, entry, &c, &handler_data, &frame, nullptr);
        if (start != point.body && start != point.resume) continue;
        if (++count != wanted) continue;
        found.frame = reinterpret_cast<void*>(frame);
        found.caller = c;
        break;
    }
    return count;
}

// runs after the host frames' own cleanup
extern "C" __attribute__((used)) void ppc_landed() {
    *t_landing.ctx = t_landing.regs;
    RtlRestoreContext(&t_landing.host, nullptr);
}

// RtlUnwindEx jumps here on the stack of the frame it stopped at
__attribute__((naked)) void Land() { __asm__("call ppc_landed\n\tint3"); }

}  // namespace

void ppc_enter_again(PPCContext& ctx, const PPCContext& regs, const PPCResumePoint& point, int nth) {
    HostFrame target;
    int frames = FindFrames(point, 0, target);
    if (frames < nth) ppc_trap(ctx, point.at, "no host frame to go on in after an exception");
    FindFrames(point, frames - nth + 1, target);
    t_landing.ctx = &ctx;
    t_landing.regs = regs;
    t_landing.regs.ctr = point.at;
    // as if called: its return address is still on the stack
    t_landing.host = target.caller;
    t_landing.host.Rsp -= 8;
    t_landing.host.Rip = reinterpret_cast<DWORD64>(point.resume);
    t_landing.host.Rcx = reinterpret_cast<DWORD64>(&ctx);
    t_landing.host.Rdx = reinterpret_cast<DWORD64>(kernel::g_base);
    // a C++ exception's code, else the host's frames skip cleanup
    EXCEPTION_RECORD record = {};
    record.ExceptionCode = 0xE06D7363;
    record.NumberParameters = 4;
    record.ExceptionInformation[0] = 0x19930520;
    CONTEXT scratch;
    RtlUnwindEx(target.frame, reinterpret_cast<void*>(&Land), &record, nullptr, &scratch, nullptr);
    __builtin_unreachable();
}
