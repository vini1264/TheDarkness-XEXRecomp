// Guest exceptions: frame handlers and unwinding, as on the console
#include <algorithm>
#include <array>
#include <atomic>
#include <utility>
#include <vector>

#include "cpu/dispatch.h"
#include "cpu/resume.h"
#include "kernel/exports.h"

namespace kernel {

namespace {

// EXCEPTION_RECORD
constexpr uint32_t kRecordCode = 0x0;
constexpr uint32_t kRecordFlags = 0x4;
constexpr uint32_t kRecordAddress = 0xC;
constexpr uint32_t kRecordParams = 0x10;
constexpr uint32_t kRecordInfo = 0x14;
constexpr uint32_t kRecordSize = 0x50;

constexpr uint32_t kNonContinuable = 0x1;
constexpr uint32_t kUnwinding = 0x2;
constexpr uint32_t kExitUnwind = 0x4;
constexpr uint32_t kTargetUnwind = 0x20;
constexpr uint32_t kCollidedUnwind = 0x40;
constexpr uint32_t kAnyUnwind = kUnwinding | kExitUnwind | kTargetUnwind | kCollidedUnwind;

constexpr uint32_t kCppException = 0xE06D7363;
constexpr uint32_t kUnwindCode = 0xC0000027;  // STATUS_UNWIND

// what a frame's handler answers
constexpr uint32_t kContinueExecution = 0;
constexpr uint32_t kContinueSearch = 1;
constexpr uint32_t kCollided = 3;

// CONTEXT
constexpr uint32_t kContextPc = 0x8;
constexpr uint32_t kContextLr = 0xC;
constexpr uint32_t kContextCtr = 0x10;
constexpr uint32_t kContextGpr = 0x18;
constexpr uint32_t kContextCr = 0x118;
constexpr uint32_t kContextXer = 0x11C;
constexpr uint32_t kContextFpscr = 0x120;
constexpr uint32_t kContextFpr = 0x128;
constexpr uint32_t kContextVr = 0x240;
constexpr uint32_t kContextSize = 0xA40;

// DISPATCHER_CONTEXT, a handler's fourth argument
constexpr uint32_t kDispatcherPc = 0x0;
constexpr uint32_t kDispatcherEntry = 0x4;  // the function's .pdata entry
constexpr uint32_t kDispatcherFrame = 0x8;
constexpr uint32_t kDispatcherContext = 0xC;
constexpr uint32_t kDispatcherSize = 0x20;

// prolog words bits 0 to 7, length 8 to 29, handler bit 31
constexpr uint32_t kPdataEntry = 8;
constexpr uint32_t kPdataPrologMask = 0xFF;
constexpr uint32_t kPdataLengthShift = 8;
constexpr uint32_t kPdataLengthMask = 0x3FFFFF;
constexpr uint32_t kPdataException = 0x80000000;
constexpr uint32_t kHandlerWord = 8;
constexpr uint32_t kHandlerDataWord = 4;

// the .pdata entry of the function holding va, 0 for none
uint32_t PdataEntry(uint32_t va) {
    const xex::Image& img = LoadedImage();
    uint32_t lo = 0;
    uint32_t hi = img.pdata_size / kPdataEntry;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        uint32_t entry = img.pdata + mid * kPdataEntry;
        uint32_t start = R32(entry);
        uint32_t words = R32(entry + 4) >> kPdataLengthShift & kPdataLengthMask;
        if (va < start) hi = mid;
        else if (va >= start + words * 4) lo = mid + 1;
        else return entry;
    }
    return 0;
}

// Unwinding a frame

struct Frame {
    PPCContext regs;  // as they are in it
    uint32_t pc;      // right after its call; 0 in CallGuest's frame

    uint32_t Sp() const { return uint32_t(regs.r[1]); }
    uint32_t Call() const { return pc - 4; }
};

// a register while a prologue runs
struct Value {
    enum Kind : uint8_t { kCallers, kNumber, kStack, kReturnAddress };
    Kind kind = kCallers;  // still the caller's
    int32_t n = 0;         // kNumber: its value, kStack: from r1 as the function was entered
};

// where a prologue keeps the caller's registers
class Prologue {
public:
    explicit Prologue(uint32_t entry) {
        r_[1] = {Value::kStack, 0};
        uint32_t start = R32(entry);
        uint32_t words = R32(entry + 4) & kPdataPrologMask;
        for (uint32_t i = 0; i < words; i++) {
            uint32_t va = start + i * 4;
            uint32_t w = R32(va);
            if (w >> 26 == 18 && (w & 3) == 1) RunHelper(va + (int32_t(w << 6) >> 6 & ~3));
            else Step(w);
        }
    }

    // the frame's registers become its caller's
    void Undo(Frame& f) const {
        uint32_t sp = moved_ ? R32(f.Sp()) : f.Sp();
        uint32_t ret = return_slot_ ? R32(sp + return_slot_) : ReturnRegister(f, sp);
        for (const Save& s : saves_) {
            uint32_t at = sp + s.offset;
            if (s.bank == Bank::kGpr) f.regs.r[s.reg] = R64(at);
            else if (s.bank == Bank::kFpr) f.regs.f[s.reg] = ppc_double(R64(at));
            else f.regs.v[s.reg] = ppc_lvx(g_base, at);
        }
        f.regs.r[1] = sp;
        f.regs.lr = ret;
        f.pc = ret;
    }

private:
    enum class Bank : uint8_t { kGpr, kFpr, kVr };
    struct Save {
        Bank bank;
        uint8_t reg;
        int32_t offset;  // from r1 as the function was entered
    };
    static constexpr uint32_t kFirstSaved = 14;  // the registers below are the callee's to use

    std::array<Value, 32> r_;
    std::vector<Save> saves_;
    int32_t return_slot_ = 0;
    bool moved_ = false;  // r1 is its own, the function's caller's behind it

    // the shared code that saves registers, up to its blr
    void RunHelper(uint32_t va) {
        constexpr uint32_t kBlr = 0x4E800020;
        constexpr int kMaxHelper = 96;
        for (int i = 0; i < kMaxHelper && R32(va) != kBlr; i++, va += 4) Step(R32(va));
    }

    void Store(Bank bank, uint32_t reg, Value at) {
        if (at.kind != Value::kStack) return;
        if (bank == Bank::kGpr && r_[reg].kind == Value::kReturnAddress) return_slot_ = at.n;
        else if (bank != Bank::kGpr || (reg >= kFirstSaved && r_[reg].kind == Value::kCallers))
            saves_.push_back({bank, uint8_t(reg), at.n});
    }

    void MoveStack(uint32_t ra, Value to) {
        r_[ra] = to;
        moved_ = moved_ || ra == 1;
    }

    // a stack address and a number, either way round
    static Value Sum(Value a, Value b) {
        if (a.kind == Value::kNumber && b.kind == Value::kStack) std::swap(a, b);
        return b.kind == Value::kNumber ? Plus(a, b.n) : Value{};
    }

    static Value Plus(Value v, int32_t n) { return {v.kind, v.n + n}; }

    void Step(uint32_t w) {
        uint32_t op = w >> 26;
        uint32_t rt = w >> 21 & 31;
        uint32_t ra = w >> 16 & 31;
        uint32_t rb = w >> 11 & 31;
        uint32_t xo = w >> 1 & 0x3FF;
        int32_t simm = int16_t(w);
        Value base = ra ? r_[ra] : Value{Value::kNumber, 0};
        switch (op) {
            case 14: r_[rt] = Plus(base, simm); return;                          // addi
            case 15: r_[rt] = Plus(base, int32_t(uint32_t(simm) << 16)); return;  // addis
            case 24: r_[ra] = {r_[rt].kind, r_[rt].n | int32_t(w & 0xFFFF)}; return;  // ori
            case 36: Store(Bank::kGpr, rt, Plus(base, simm)); return;             // stw
            case 37: MoveStack(ra, Plus(base, simm)); return;                     // stwu
            case 54: Store(Bank::kFpr, rt, Plus(base, simm)); return;             // stfd
            case 62: Store(Bank::kGpr, rt, Plus(base, simm & ~3)); return;        // std
        }
        Value indexed = Sum(base, r_[rb]);
        constexpr uint32_t kMflr = 0x7C0802A6;
        constexpr uint32_t kStwux = 183;
        constexpr uint32_t kStvx = 231;
        constexpr uint32_t kStvx128 = 0x1C3;
        if ((w & ~(31u << 21)) == kMflr) r_[rt] = {Value::kReturnAddress, 0};
        else if (op == 31 && xo == kStwux) MoveStack(ra, indexed);
        else if (op == 31 && xo == kStvx) Store(Bank::kVr, rt, indexed);
        else if (op == 4 && (w & 0x7F3) == kStvx128) Store(Bank::kVr, rt | (w & 0xC) << 3, indexed);
    }

    // a function that saves no return address keeps it in a register
    uint32_t ReturnRegister(const Frame& f, uint32_t sp) const {
        for (uint32_t n = kFirstSaved; n < 32; n++)
            if (r_[n].kind == Value::kReturnAddress) return uint32_t(f.regs.r[n]);
        return R32(sp - 8);
    }
};

Frame CallerOf(const Frame& f, uint32_t entry) {
    Frame caller = f;
    if (entry) {
        Prologue(entry).Undo(caller);
        return caller;
    }
    uint32_t sp = R32(f.Sp());
    caller.regs.r[1] = sp;
    caller.pc = R32(sp - 8);
    return caller;
}

// false at the end of the stack
bool LeaveHostCall(Frame& f) {
    uint32_t back = R32(f.Sp());
    if (!back) return false;
    f.regs.r[1] = back;
    f.pc = R32(back - 8);
    return true;
}

// Guest side records

void SaveContext(uint32_t at, const Frame& f) {
    const PPCContext& c = f.regs;
    std::memset(HostPtr(at), 0, kContextSize);
    W32(at + kContextPc, f.pc);
    W32(at + kContextLr, uint32_t(c.lr));
    W64(at + kContextCtr, c.ctr);
    for (uint32_t n = 0; n < 32; n++) W64(at + kContextGpr + n * 8, c.r[n]);
    uint32_t cr = 0;
    for (const PPCCr& field : c.cr) cr = cr << 4 | field.lt << 3 | field.gt << 2 | field.eq << 1 | field.so;
    W32(at + kContextCr, cr);
    W32(at + kContextXer, uint32_t(c.xer_so) << 31 | uint32_t(c.xer_ov) << 30 | uint32_t(c.xer_ca) << 29);
    W64(at + kContextFpscr, c.fpscr);
    for (uint32_t n = 0; n < 32; n++) W64(at + kContextFpr + n * 8, ppc_bits(c.f[n]));
    for (uint32_t n = 0; n < 128; n++) ppc_stvx(g_base, at + kContextVr + n * 16, c.v[n]);
}

void LoadContext(uint32_t at, Frame& f) {
    PPCContext& c = f.regs;
    f.pc = R32(at + kContextPc);
    c.lr = R32(at + kContextLr);
    c.ctr = R64(at + kContextCtr);
    for (uint32_t n = 0; n < 32; n++) c.r[n] = R64(at + kContextGpr + n * 8);
    uint32_t cr = R32(at + kContextCr);
    for (uint32_t n = 0; n < 8; n++) {
        uint32_t field = cr >> (28 - n * 4);
        c.cr[n] = {(field & 8) != 0, (field & 4) != 0, (field & 2) != 0, (field & 1) != 0};
    }
    uint32_t xer = R32(at + kContextXer);
    c.xer_so = xer >> 31;
    c.xer_ov = xer >> 30 & 1;
    c.xer_ca = xer >> 29 & 1;
    for (uint32_t n = 0; n < 32; n++) c.f[n] = ppc_double(R64(at + kContextFpr + n * 8));
    for (uint32_t n = 0; n < 128; n++) c.v[n] = ppc_lvx(g_base, at + kContextVr + n * 16);
}

// room on the guest's stack for the records its handlers read
class GuestRoom {
public:
    GuestRoom(PPCContext& ctx, uint32_t size) : ctx_(ctx), sp_(ctx.r[1]) {
        constexpr uint32_t kLinkArea = 0x60;
        uint32_t sp = (uint32_t(sp_) - size - kLinkArea) & ~15u;
        W32(sp, R32(uint32_t(sp_)));  // part of the frame below it, as alloca leaves it
        ctx.r[1] = sp;
        next_ = sp + kLinkArea;
    }
    ~GuestRoom() { ctx_.r[1] = sp_; }
    GuestRoom(const GuestRoom&) = delete;
    GuestRoom& operator=(const GuestRoom&) = delete;

    uint32_t Take(uint32_t size) {
        uint32_t at = next_;
        next_ += (size + 15) & ~15u;
        std::memset(HostPtr(at), 0, size);
        return at;
    }

private:
    PPCContext& ctx_;
    uint64_t sp_;
    uint32_t next_;
};

struct Records {
    uint32_t record;
    uint32_t context;
    uint32_t dispatcher;
};

bool HasHandler(uint32_t entry) { return entry && R32(entry + 4) & kPdataException; }

// handler(record, frame: its caller's r1, context, dispatcher)
uint32_t CallHandler(PPCContext& ctx, const Records& at, uint32_t entry, const Frame& f, uint32_t frame) {
    W32(at.dispatcher + kDispatcherPc, f.Call());
    W32(at.dispatcher + kDispatcherEntry, entry);
    W32(at.dispatcher + kDispatcherFrame, frame);
    W32(at.dispatcher + kDispatcherContext, at.context);
    uint32_t handler = R32(R32(entry) - kHandlerWord);
    return uint32_t(CallGuest(ctx, handler, {at.record, frame, at.context, at.dispatcher}));
}

// true: continues where it was raised
bool Dispatch(PPCContext& ctx, uint32_t record) {
    Frame f{ctx, uint32_t(ctx.lr)};
    GuestRoom room(ctx, kContextSize + kDispatcherSize);
    Records at{record, room.Take(kContextSize), room.Take(kDispatcherSize)};
    SaveContext(at.context, f);
    for (;;) {
        if (!f.pc) {
            if (!LeaveHostCall(f)) return false;
            continue;
        }
        uint32_t entry = PdataEntry(f.Call());
        Frame caller = CallerOf(f, entry);
        if (HasHandler(entry) && CallHandler(ctx, at, entry, f, caller.Sp()) == kContinueExecution) return true;
        f = caller;
    }
}

// Unwinding

// an RtlUnwind in progress, a nested one can meet it
struct ActiveUnwind {
    uint32_t sp;
    Records at;
    ActiveUnwind* outer;
};
thread_local ActiveUnwind* t_unwind = nullptr;
thread_local uint32_t t_target_pc = 0;  // where the RtlUnwind calling a handler goes on

// goes on in the title's code at pc
[[noreturn]] void GoOn(PPCContext& ctx, Frame f, uint32_t pc) {
    const PPCResumePoint* point = dispatch::ResumePoint(pc);
    if (!point) ppc_trap(ctx, pc, "an exception goes on in code that was not recompiled for it");
    // the unwinds and handlers above end here
    while (t_unwind && t_unwind->sp < f.Sp()) t_unwind = t_unwind->outer;
    // the function's frames from here to the first call
    PPCContext regs = f.regs;
    f.pc = pc + 4;
    int nth = 0;
    for (;;) {
        if (!f.pc) {
            if (!LeaveHostCall(f)) break;
            continue;
        }
        uint32_t entry = PdataEntry(f.Call());
        if (entry && R32(entry) == point->function) nth++;
        f = CallerOf(f, entry);
    }
    ppc_enter_again(ctx, regs, *point, nth);
}

class UnwindScope {
public:
    UnwindScope(uint32_t sp, const Records& at) : unwind_{sp, at, t_unwind} { t_unwind = &unwind_; }
    ~UnwindScope() { t_unwind = unwind_.outer; }
    UnwindScope(const UnwindScope&) = delete;
    UnwindScope& operator=(const UnwindScope&) = delete;
    const ActiveUnwind* Outer() const { return unwind_.outer; }

private:
    ActiveUnwind unwind_;
};

// the frame another unwind was at
void TakeOver(uint32_t dispatcher, Frame& f) {
    LoadContext(R32(dispatcher + kDispatcherContext), f);
    f.pc = R32(dispatcher + kDispatcherPc) + 4;
}

// Handlers up to target's own; returns if target_pc is the call's
void Unwind(PPCContext& ctx, uint32_t target, uint32_t target_pc, uint32_t record, uint64_t value) {
    Frame f{ctx, uint32_t(ctx.lr)};
    uint32_t sp = f.Sp();
    uint32_t after_call = f.pc;
    GuestRoom room(ctx, kRecordSize + kContextSize + kDispatcherSize + 32);
    Records at{record, room.Take(kContextSize), room.Take(kDispatcherSize)};
    if (!record) {
        at.record = room.Take(kRecordSize);
        W32(at.record + kRecordCode, kUnwindCode);
        W32(at.record + kRecordAddress, f.pc);
    }
    UnwindScope scope(uint32_t(ctx.r[1]), at);
    // a C++ rethrow comes with the record of the first unwind
    uint32_t flags = (R32(at.record + kRecordFlags) & ~kAnyUnwind) | kUnwinding | (target ? 0 : kExitUnwind);
    uint32_t collided = 0;
    for (;;) {
        if (!f.pc) {
            const ActiveUnwind* met = scope.Outer();
            while (met && met->sp != R32(f.Sp())) met = met->outer;
            if (met) {
                TakeOver(met->at.dispatcher, f);
                collided = kCollidedUnwind;
            } else if (!LeaveHostCall(f)) {
                if (!target) return;
                ppc_trap(ctx, target_pc, "RtlUnwind to a frame that is not on the stack");
            }
            continue;
        }
        uint32_t entry = PdataEntry(f.Call());
        Frame caller = CallerOf(f, entry);
        bool last = caller.Sp() == target;
        if (HasHandler(entry)) {
            W32(at.record + kRecordFlags, flags | collided | (last ? kTargetUnwind : 0));
            SaveContext(at.context, f);
            t_target_pc = target_pc;
            collided = 0;
            if (CallHandler(ctx, at, entry, f, caller.Sp()) == kCollided) {
                TakeOver(at.dispatcher, f);
                collided = kCollidedUnwind;
                continue;
            }
            if (last) LoadContext(at.context, f);  // the C++ runtime puts its own there
        }
        if (last) break;
        f = caller;
    }
    W32(at.record + kRecordFlags, flags);
    if (target_pc == after_call && f.Sp() == sp) return;
    f.regs.r[3] = value;
    GoOn(ctx, f, target_pc);
}

// {begin, end, filter or 1, target or 0 for a __finally}, counted
struct Scope {
    uint32_t begin;
    uint32_t end;
    uint32_t filter;  // the __finally block when target is 0
    uint32_t target;
    bool Has(uint32_t va) const { return va >= begin && va < end; }
};
constexpr uint32_t kScopeSize = 16;
constexpr uint32_t kFilterAlways = 1;

Scope ReadScope(uint32_t table, uint32_t i) {
    uint32_t at = table + 4 + i * kScopeSize;
    return {R32(at), R32(at + 4), R32(at + 8), R32(at + 12)};
}

// finds its function's variables by the frame in r12
int32_t CallBlock(PPCContext& ctx, uint32_t block, uint32_t argument, uint32_t frame) {
    ctx.r[12] = frame;
    return int32_t(CallGuest(ctx, block, {argument, frame}));
}

uint32_t SearchScopes(PPCContext& ctx, uint32_t table, uint32_t pc, uint32_t record, uint32_t frame, uint32_t context) {
    GuestRoom room(ctx, 16);
    uint32_t pointers = room.Take(8);  // EXCEPTION_POINTERS
    W32(pointers, record);
    W32(pointers + 4, context);
    for (uint32_t i = 0, n = R32(table); i < n; i++) {
        Scope s = ReadScope(table, i);
        if (!s.target || !s.Has(pc)) continue;
        int32_t verdict = s.filter == kFilterAlways ? 1 : CallBlock(ctx, s.filter, pointers, frame);
        if (verdict < 0) return kContinueExecution;
        if (verdict > 0) Unwind(ctx, frame, s.target, record, R32(record + kRecordCode));
    }
    return kContinueSearch;
}

void RunFinallyBlocks(PPCContext& ctx, uint32_t table, uint32_t dispatcher, uint32_t frame, bool last) {
    uint32_t target_pc = t_target_pc;
    for (uint32_t i = 0, n = R32(table); i < n; i++) {
        Scope s = ReadScope(table, i);
        if (!s.Has(R32(dispatcher + kDispatcherPc))) continue;
        // going on inside this block or its __except: not left
        if (last && (s.Has(target_pc) || s.target == target_pc)) return;
        if (s.target) continue;
        W32(dispatcher + kDispatcherPc, s.end);  // an exception inside the block doesn't run it again
        CallBlock(ctx, s.filter, 1, frame);
    }
}

// two frames up: RaiseException's caller is the C++ runtime
void LogThrow(PPCContext& ctx) {
    constexpr int kLogged = 16;
    static std::atomic<int> throws{0};
    if (throws.fetch_add(1) >= kLogged) return;
    Frame f{ctx, uint32_t(ctx.lr)};
    for (int i = 0; i < 2; i++) f = CallerOf(f, PdataEntry(f.Call()));
    LOGR("C++ throw from %08X", f.Call());
}

[[noreturn]] void Unhandled(PPCContext& ctx, uint32_t record, const char* what) {
    LOGE("%s: code %08X flags %X address %08X params %u", what, R32(record + kRecordCode), R32(record + kRecordFlags),
         R32(record + kRecordAddress), R32(record + kRecordParams));
    uint32_t params = std::min<uint32_t>(R32(record + kRecordParams), 4);
    for (uint32_t i = 0; i < params; i++) LOGE("  param %u = %08X", i, R32(record + kRecordInfo + i * 4));
    ppc_trap(ctx, uint32_t(ctx.lr), what);
}

}  // namespace

// (record)
KERNEL_EXPORT(0x136, RtlRaiseException) {
    uint32_t record = a[0];
    if (R32(record + kRecordCode) == kCppException) LogThrow(ctx);
    bool goes_on = Dispatch(ctx, record);
    if (!goes_on) Unhandled(ctx, record, "unhandled exception");
    if (R32(record + kRecordFlags) & kNonContinuable) Unhandled(ctx, record, "exception that can't continue");
    return 0;
}

// (target frame, target address, record, return value)
KERNEL_EXPORT(0x147, RtlUnwind) {
    Unwind(ctx, a[0], a[1], a[2], a.Wide(3));
    return a.Wide(3);
}

// (record, frame, context, dispatcher)
KERNEL_EXPORT(0x1A5, __C_specific_handler) {
    uint32_t record = a[0];
    uint32_t frame = a[1];
    uint32_t dispatcher = a[3];
    uint32_t table = R32(R32(R32(dispatcher + kDispatcherEntry)) - kHandlerDataWord);
    uint32_t flags = R32(record + kRecordFlags);
    if (!(flags & kAnyUnwind)) return SearchScopes(ctx, table, R32(dispatcher + kDispatcherPc), record, frame, a[2]);
    RunFinallyBlocks(ctx, table, dispatcher, frame, flags & kTargetUnwind);
    return kContinueSearch;
}

// (context): the C++ runtime goes on using r3
KERNEL_EXPORT(0x119, RtlCaptureContext) {
    SaveContext(a[0], Frame{ctx, uint32_t(ctx.lr)});
    return a.Wide(0);
}

}  // namespace kernel

// the C++ runtime leaves a catch block this way
void ppc_resume(PPCContext& ctx, uint8_t*) {
    uint32_t at = uint32_t(ctx.lr);
    if (dispatch::ResumePoint(at)) kernel::GoOn(ctx, kernel::Frame{ctx, 0}, at);
}
