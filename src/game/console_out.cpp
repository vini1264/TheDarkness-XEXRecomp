// Restores the developer console output
#include <atomic>
#include <string>

#include "core/log.h"
#include "game/console.h"
#include "game/guest_registry.h"
#include "xdk/hle.h"

namespace {

constexpr uint32_t kRing = 0x1C;
constexpr uint32_t kHead = 0x20;
constexpr uint32_t kTail = 0x24;
constexpr uint32_t kShown = 0x28;      // newest line shown + 1
constexpr uint32_t kEntry = 0x20;
constexpr uint32_t kEntryText = 8;
constexpr uint32_t kEntryTime = 16;
constexpr uint32_t kEntryOlder = 24;
constexpr uint32_t kEntryOlder2 = 28;
constexpr uint32_t kHistory = 0x50;
constexpr uint32_t kRenderStart = 1200;  // renderer clock start (double)

std::atomic<uint32_t> g_console = 0;
std::atomic<uint32_t> g_renderer = 0;
bool g_not_run = false;

double Load64(uint32_t va) {
    uint64_t v = (uint64_t(kernel::R32(va)) << 32) | kernel::R32(va + 4);
    double d;
    std::memcpy(&d, &v, 8);
    return d;
}

void Store64(uint32_t va, double d) {
    uint64_t v;
    std::memcpy(&v, &d, 8);
    kernel::W32(va, uint32_t(v >> 32));
    kernel::W32(va + 4, uint32_t(v));
}

uint32_t Wrap(int32_t index, int32_t count) {
    index %= count;
    return uint32_t(index < 0 ? index + count : index);
}

// from a guest string object, or a C string
void AddLine(PPCContext& ctx, uint8_t* base, uint32_t text_object, const char* text = nullptr) {
    uint32_t con = g_console.load();
    if (!con) return;
    uint32_t ring = kernel::R32(con + kRing);
    if (!ring) return;
    int32_t count = int32_t(kernel::R32(ring + 4));
    uint32_t data = kernel::R32(ring + 0x18);
    if (count <= 1 || !data) return;
    uint32_t head = kernel::R32(con + kHead), tail = kernel::R32(con + kTail), shown = kernel::R32(con + kShown);
    if (head >= uint32_t(count) || tail >= uint32_t(count) || shown >= uint32_t(count)) return;

    guest_reg::Guest g(ctx, base);
    uint32_t entry = data + head * kEntry;
    if (text) {
        uint32_t holder = uint32_t(ctx.r[1]) + 0x80;
        g.Call(SYM_String_Make, holder, g.Str(text));
        g.Call(SYM_String_Assign, entry + kEntryText, holder);
        g.Call(SYM_String_Destroy, holder);
    } else {
        g.Call(SYM_String_Assign, entry + kEntryText, text_object);
    }
    double now = 0;
    if (uint32_t renderer = g_renderer.load()) {
        uint32_t at = uint32_t(ctx.r[1]) + 0x80;
        Store64(at, 0.0);
        g.Call(SYM_Time_Now, at);
        now = Load64(at) - Load64(renderer + kRenderStart);
    }
    Store64(entry + kEntryTime, now);
    uint32_t older = head != tail ? data + Wrap(int32_t(head) - 1, count) * kEntry : 0;
    kernel::W32(entry + kEntryOlder, older);
    kernel::W32(entry + kEntryOlder2, older);

    uint32_t next = Wrap(int32_t(head) + 1, count);
    if (shown == head) kernel::W32(con + kShown, next);  // not scrolled up
    if (next == tail) {  // full: drop the oldest
        tail = Wrap(int32_t(tail) + 1, count);
        kernel::W32(con + kTail, tail);
        kernel::W32(data + tail * kEntry + kEntryOlder, 0);
        kernel::W32(data + tail * kEntry + kEntryOlder2, 0);
        if (kernel::R32(con + kShown) == next) kernel::W32(con + kShown, tail);
    }
    kernel::W32(con + kHead, next);
}

}  // namespace

// key handler
PPC_EXTERN_FUNC(__imp__sub_82782FF8);
PPC_FUNC(sub_82782FF8) {
    g_console = uint32_t(ctx.r[3]);
    __imp__sub_82782FF8(ctx, base);
}

// renderer
PPC_EXTERN_FUNC(__imp__sub_820DCC78);
PPC_FUNC(sub_820DCC78) {
    g_renderer = uint32_t(ctx.r[3]);
    __imp__sub_820DCC78(ctx, base);
}

// runs a typed line
PPC_EXTERN_FUNC(__imp__sub_82782D48);
PPC_FUNC(sub_82782D48) {
    g_console = uint32_t(ctx.r[3]);
    std::string line = guest_reg::Text(base, uint32_t(ctx.r[4]));
    if (!line.empty()) AddLine(ctx, base, 0, ("> " + line).c_str());
    g_not_run = false;
    __imp__sub_82782D48(ctx, base);
    if (g_not_run) AddLine(ctx, base, 0, "\xA7" "cf00ERROR: not a command, or its arguments wrong");
}

bool console::Type(PPCContext& ctx, uint8_t* base, uint32_t console, const char* line) {
    guest_reg::Guest g(ctx, base);
    uint32_t holder = uint32_t(ctx.r[1]) + 0x80;
    g.Call(SYM_String_Make, holder, g.Str(line));
    ctx.r[3] = console;
    ctx.r[4] = holder;
    sub_82782D48(ctx, base);
    return !g_not_run;
}

// r4: compiled script, 0 on failure
void ConsoleCompiled(PPCContext& ctx, uint8_t* base) {
    (void)base;
    if (!ctx.r[4]) g_not_run = true;
}

void ConsoleEcho(PPCContext& ctx, uint8_t* base) {
    AddLine(ctx, base, uint32_t(ctx.r[30]));
}

void ConsoleCls(PPCContext& ctx, uint8_t* base) {
    AddLine(ctx, base, uint32_t(ctx.r[1]) + 80);
}

void ConsoleHistory(PPCContext& ctx, uint8_t* base) {
    uint32_t list = kernel::R32(uint32_t(ctx.r[28]) + 4);
    if (!list) return;
    uint32_t index = uint32_t(ctx.r[30]);
    if (index >= kernel::R32(list + 4)) return;
    AddLine(ctx, base, kernel::R32(list + 0x18) + index * 8);
}

void ConsoleError(PPCContext& ctx, uint8_t* base) {
    AddLine(ctx, base, uint32_t(ctx.r[1]) + 104);
}

// one command name per call, r31 left
void ConsoleHelp(PPCContext& ctx, uint8_t* base) {
    uint32_t list = kernel::R32(uint32_t(ctx.r[1]) + 84);
    if (!list) return;
    uint32_t count = kernel::R32(list + 4), left = uint32_t(ctx.r[31]);
    if (!left || left > count) return;
    AddLine(ctx, base, kernel::R32(list + 0x18) + (count - left) * 8);
}
