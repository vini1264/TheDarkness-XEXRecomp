#include "cpu/dispatch.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <xmmintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "image_symbols.h"
#include "kernel/kernel.h"

// CRT functions the game DLL calls, forwarded
#pragma comment(linker, "/EXPORT:memcpy=vcruntime140.memcpy")
#pragma comment(linker, "/EXPORT:memmove=vcruntime140.memmove")
#pragma comment(linker, "/EXPORT:memset=vcruntime140.memset")
#pragma comment(linker, "/EXPORT:_setjmp=vcruntime140.__intrinsic_setjmp")
#pragma comment(linker, "/EXPORT:fma=ucrtbase.fma")
#pragma comment(linker, "/EXPORT:fmaf=ucrtbase.fmaf")
#pragma comment(linker, "/EXPORT:exp2f=ucrtbase.exp2f")
#pragma comment(linker, "/EXPORT:log2f=ucrtbase.log2f")

namespace {

std::vector<PPCFunc*> g_table;
std::vector<PPCFunc*> g_imports;
uint32_t g_lo = 0;
uint32_t g_hi = 0;
const PPCFuncMapping* g_mappings = nullptr;
const PPCImport* g_import_list = nullptr;
PPCFunc* const* g_bodies = nullptr;
const uint8_t* g_exact = nullptr;
const uint32_t* g_symbols = nullptr;
const PPCResumePoint* g_resume_points = nullptr;
size_t g_resume_count = 0;
uint32_t g_entry = 0;

#ifdef IMAGE_LAYOUT_KEYS
static_assert(IMAGE_LAYOUT_KEYS <= dispatch::kMaxLayoutKeys);

// false when built for other keys
bool TakeLayout(const uint32_t* layout) {
    if (!layout || layout[0] != IMAGE_LAYOUT_KEYS) return false;
    std::copy_n(layout + 1, IMAGE_LAYOUT_KEYS, dispatch::g_layout);
    return true;
}
#endif

// host functions the guest reaches by address
constexpr uint32_t kHostThunkBase = 0x9F000000;
constexpr uint32_t kMaxHostThunks = 4096;
std::array<std::atomic<PPCFunc*>, kMaxHostThunks> g_host_thunks;
std::atomic<uint32_t> g_host_thunk_count{0};
std::mutex g_host_lock;

PPCFunc* HostThunkFn(uint32_t va) {
    if (va < kHostThunkBase || (va & 3)) return nullptr;
    uint32_t i = (va - kHostThunkBase) / 4;
    if (i >= g_host_thunk_count.load(std::memory_order_acquire)) return nullptr;
    return g_host_thunks[i].load(std::memory_order_relaxed);
}

struct Export {
    kernel::ExportFn fn = nullptr;
    uint32_t data = 0;
};

// filled by static initializers, built on first use
std::unordered_map<uint32_t, Export>& Exports() {
    static std::unordered_map<uint32_t, Export> exports;
    return exports;
}

uint32_t Key(kernel::Library lib, uint32_t ordinal) { return uint32_t(lib) << 16 | ordinal; }

const Export* FindEntry(kernel::Library lib, uint32_t ordinal) {
    auto it = Exports().find(Key(lib, ordinal));
    return it == Exports().end() ? nullptr : &it->second;
}

// one stub per missing import, the trap names it
constexpr uint32_t kMaxMissing = 2048;
std::array<PPCImport, kMaxMissing> g_missing;
uint32_t g_missing_count = 0;

[[noreturn]] void MissingImport(PPCContext& ctx, uint32_t slot) {
    const PPCImport& im = g_missing[slot];
    LOGE("%s export 0x%X is not implemented, called from %08X", im.library, im.ordinal, uint32_t(ctx.lr));
    ppc_trap(ctx, uint32_t(ctx.lr), "unimplemented import");
}

template <uint32_t N>
void MissingStub(PPCContext& ctx, uint8_t*) {
    MissingImport(ctx, N);
}

template <uint32_t... N>
constexpr std::array<PPCFunc*, sizeof...(N)> MissingStubs(std::integer_sequence<uint32_t, N...>) {
    return {&MissingStub<N>...};
}

constexpr auto kMissingStubs = MissingStubs(std::make_integer_sequence<uint32_t, kMaxMissing>{});

PPCFunc* BindImport(const PPCImport& im) {
    if (PPCFunc* fn = kernel::FindExport(kernel::LibraryFromName(im.library), im.ordinal)) return fn;
    LOGR("imports: %s 0x%X is not implemented", im.library, im.ordinal);
    if (g_missing_count == kMaxMissing) {
        LOGE("imports: more than %u missing imports, raise kMaxMissing", kMaxMissing);
        std::abort();
    }
    g_missing[g_missing_count] = im;
    return kMissingStubs[g_missing_count++];
}

void BindImports() {
    for (const PPCImport* im = g_import_list; im->library; im++) g_imports.push_back(BindImport(*im));
    LOGR("imports: %zu bound, %u missing", g_imports.size() - g_missing_count, g_missing_count);
}

// the title's own DLLs whose images are loaded
constexpr uint32_t kMaxModules = 16;
std::array<std::atomic<const dispatch::Module*>, kMaxModules> g_modules;

const dispatch::Module* ModuleAt(uint32_t va) {
    for (auto& slot : g_modules) {
        const dispatch::Module* m = slot.load(std::memory_order_acquire);
        if (m && m->Has(va)) return m;
    }
    return nullptr;
}

bool InTitle(uint32_t va) { return va >= g_lo && va < g_hi; }

template <typename T>
T* Exported(HMODULE dll, const char* name) {
    return reinterpret_cast<T*>(GetProcAddress(dll, name));
}

// tables from xex_recomp --module
std::unique_ptr<dispatch::Module> ReadModule(HMODULE dll) {
    auto* mappings = Exported<const PPCFuncMapping>(dll, "PPCFuncMappings");
    auto* imports = Exported<const PPCImport>(dll, "PPCImports");
    auto* bound = Exported<PPCFunc*>(dll, "PPCModuleImports");
    auto* lo = Exported<const uint32_t>(dll, "PPCCodeBase");
    auto* hi = Exported<const uint32_t>(dll, "PPCCodeEnd");
    auto* entry = Exported<const uint32_t>(dll, "PPCEntryPoint");
    if (!mappings || !imports || !bound || !lo || !hi || !entry) return nullptr;
    auto m = std::make_unique<dispatch::Module>();
    m->entry = *entry;
    m->lo = *lo;
    m->hi = *hi;
    m->table.assign((m->hi - m->lo) / 4, nullptr);
    for (const PPCFuncMapping* f = mappings; f->host; f++)
        if (m->Has(f->guest)) m->table[(f->guest - m->lo) / 4] = f->host;
    for (; imports->library; imports++) *bound++ = BindImport(*imports);
    return m;
}

}  // namespace

namespace dispatch {

// data comes by name; delay-load imports carry only functions
bool Load(const std::filesystem::path& dll) {
    HMODULE m = LoadLibraryW(dll.c_str());
    if (!m) return false;
    g_mappings = reinterpret_cast<const PPCFuncMapping*>(GetProcAddress(m, "PPCFuncMappings"));
    g_import_list = reinterpret_cast<const PPCImport*>(GetProcAddress(m, "PPCImports"));
    auto* lo = reinterpret_cast<const uint32_t*>(GetProcAddress(m, "PPCCodeBase"));
    auto* hi = reinterpret_cast<const uint32_t*>(GetProcAddress(m, "PPCCodeEnd"));
    auto* entry = reinterpret_cast<const uint32_t*>(GetProcAddress(m, "PPCEntryPoint"));
    g_bodies = reinterpret_cast<PPCFunc* const*>(GetProcAddress(m, "PPCBodies"));
    g_exact = reinterpret_cast<const uint8_t*>(GetProcAddress(m, "PPCExactCallees"));
    g_symbols = reinterpret_cast<const uint32_t*>(GetProcAddress(m, "PPCSymbols"));
    g_resume_points = reinterpret_cast<const PPCResumePoint*>(GetProcAddress(m, "PPCResumePoints"));
    if (!g_mappings || !g_import_list || !lo || !hi || !entry || !g_bodies || !g_exact || !g_symbols) return false;
    auto* key = reinterpret_cast<const char*>(GetProcAddress(m, "PPCSymbolsKey"));
    if (!key || std::string_view(key) != IMAGE_SYMBOLS_KEY) {
        LOGE("dispatch: %ls was built for another build of this executable (symbols %s, here %s)",
             dll.filename().c_str(), key ? key : "unmarked", IMAGE_SYMBOLS_KEY);
        return false;
    }
    if (!g_resume_points) return false;
    while (g_resume_points[g_resume_count].at) g_resume_count++;
#ifdef IMAGE_LAYOUT_KEYS
    if (!TakeLayout(reinterpret_cast<const uint32_t*>(GetProcAddress(m, "PPCLayout")))) return false;
#endif
    g_lo = *lo;
    g_hi = *hi;
    g_entry = *entry;
    return true;
}

uint32_t EntryPoint() { return g_entry; }
bool InCode(uint32_t va) { return InTitle(va) || ModuleAt(va); }
PPCFunc* const* Table() { return g_table.data(); }
PPCFunc* const* Imports() { return g_imports.data(); }

void Init() {
    g_table.assign((g_hi - g_lo) / 4, nullptr);
    size_t n = 0;
    for (const PPCFuncMapping* m = g_mappings; m->host; m++, n++) {
        if (InTitle(m->guest)) g_table[(m->guest - g_lo) / 4] = m->host;
        if (g_exact[n] && m->host != m->body) {
            LOGE("dispatch: sub_%08X has a host override the recompiler did not see, name it in [symbols]", m->guest);
            std::abort();
        }
    }
    LOGR("dispatch: %zu functions over %08X..%08X", n, g_lo, g_hi);
    BindImports();
}

PPCFunc* Body(uint32_t index) { return g_bodies[index]; }

const PPCResumePoint* ResumePoint(uint32_t at) {
    const PPCResumePoint* end = g_resume_points + g_resume_count;
    auto before = [](const PPCResumePoint& p, uint32_t va) { return p.at < va; };
    const PPCResumePoint* p = std::lower_bound(g_resume_points, end, at, before);
    return p != end && p->at == at ? p : nullptr;
}

uint32_t Symbol(uint32_t index) { return g_symbols[index]; }

uint32_t g_layout[kMaxLayoutKeys] = {};

PPCFunc* Find(uint32_t guest) {
    if (guest & 3) return nullptr;
    if (InTitle(guest)) return g_table[(guest - g_lo) / 4];
    const Module* m = ModuleAt(guest);
    return m ? m->table[(guest - m->lo) / 4] : nullptr;
}

// called by one thread at a time (kernel/modules.cpp)
const Module* LoadModule(const std::filesystem::path& dll) {
    static std::map<HMODULE, std::unique_ptr<Module>> loaded;
    HMODULE handle = LoadLibraryW(dll.c_str());
    if (!handle) return nullptr;
    auto [it, first] = loaded.try_emplace(handle);
    if (first) it->second = ReadModule(handle);
    return it->second.get();
}

bool Activate(const Module& module) {
    for (auto& slot : g_modules) {
        const Module* none = nullptr;
        if (slot.compare_exchange_strong(none, &module)) return true;
    }
    LOGE("dispatch: more than %u title DLLs loaded", kMaxModules);
    return false;
}

void Deactivate(const Module& module) {
    for (auto& slot : g_modules) {
        const Module* active = &module;
        if (slot.compare_exchange_strong(active, nullptr)) return;
    }
}

uint32_t HostThunk(PPCFunc* fn) {
    std::lock_guard<std::mutex> lock(g_host_lock);
    uint32_t count = g_host_thunk_count.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < count; i++)
        if (g_host_thunks[i].load(std::memory_order_relaxed) == fn) return kHostThunkBase + i * 4;
    if (count == kMaxHostThunks) {
        LOGE("dispatch: more than %u host thunks", kMaxHostThunks);
        std::abort();
    }
    g_host_thunks[count].store(fn, std::memory_order_relaxed);
    g_host_thunk_count.store(count + 1, std::memory_order_release);
    return kHostThunkBase + count * 4;
}

}  // namespace dispatch

namespace kernel {

uint8_t* g_base = nullptr;

Library LibraryFromName(const char* name) {
    if (!std::strcmp(name, "xboxkrnl.exe")) return Library::Kernel;
    if (!std::strcmp(name, "xam.xex")) return Library::Xam;
    if (!std::strcmp(name, "xbdm.xex")) return Library::Xbdm;
    return Library::Unknown;
}

void RegisterExport(Library lib, uint32_t ordinal, ExportFn fn) {
    Export& e = Exports()[Key(lib, ordinal)];
    e.fn = fn;
}

uint32_t RegisterData(Library lib, uint32_t ordinal, uint32_t size) {
    static uint32_t next = mem::kKernelDataBase;
    Export& e = Exports()[Key(lib, ordinal)];
    if (e.data) return e.data;
    e.data = next;
    next += (size + 15) & ~15u;
    return e.data;
}

ExportFn FindExport(Library lib, uint32_t ordinal) {
    const Export* e = FindEntry(lib, ordinal);
    return e ? e->fn : nullptr;
}

uint32_t ExportAddress(Library lib, uint32_t ordinal) {
    const Export* e = FindEntry(lib, ordinal);
    if (!e) return 0;
    if (e->data) return e->data;
    return e->fn ? dispatch::HostThunk(e->fn) : 0;
}

uint64_t CallGuest(PPCContext& ctx, uint32_t fn, const uint32_t* args, size_t count) {
    constexpr uint32_t kLinkArea = 0x60;
    uint64_t saved_args[kRegisterArgs];
    std::memcpy(saved_args, &ctx.r[3], sizeof(saved_args));
    uint64_t saved_lr = ctx.lr;
    uint64_t saved_sp = ctx.r[1];
    uint32_t stack_args = count > kRegisterArgs ? uint32_t(count) - kRegisterArgs : 0;
    uint32_t frame = (kLinkArea + stack_args * kStackSlot + 15) & ~15u;
    uint32_t sp = uint32_t(saved_sp) - frame;
    W32(sp, uint32_t(saved_sp));
    W32(uint32_t(saved_sp) - 8, uint32_t(saved_lr));  // exceptions unwind on to the title code that called the host
    for (uint32_t i = 0; i < count; i++) {
        if (i < kRegisterArgs) {
            ctx.r[3 + i] = args[i];
            continue;
        }
        uint32_t slot = sp + kFirstStackArg - 4 + (i - kRegisterArgs) * kStackSlot;
        W64(slot, args[i]);
    }
    ctx.r[1] = sp;
    ctx.lr = 0;  // blr returns through the host stack; marks this frame
    ppc_icall(ctx, g_base, fn);
    uint64_t result = ctx.r[3];
    std::memcpy(&ctx.r[3], saved_args, sizeof(saved_args));
    ctx.lr = saved_lr;
    ctx.r[1] = saved_sp;
    return result;
}

std::vector<GuestFrame> GuestStack(const PPCContext& ctx, int frames) {
    std::vector<GuestFrame> out;
    uint32_t sp = uint32_t(ctx.r[1]);
    for (int i = 0; i < frames && mem::IsCommitted(sp); i++) {
        uint32_t back = R32(sp);
        if (back <= sp || !mem::IsCommitted(back - 8)) break;
        uint32_t ret = R32(back - 8);
        if (dispatch::InCode(ret)) out.push_back({back, ret});
        sp = back;
    }
    return out;
}

void LogGuestStack(PPCContext& ctx, int frames) {
    LOGE("  r1 %08X lr %08X ctr %08X r3 %08X r4 %08X r5 %08X r6 %08X", uint32_t(ctx.r[1]), uint32_t(ctx.lr),
         uint32_t(ctx.ctr), uint32_t(ctx.r[3]), uint32_t(ctx.r[4]), uint32_t(ctx.r[5]), uint32_t(ctx.r[6]));
    for (const GuestFrame& f : GuestStack(ctx, frames)) LOGE("  frame %08X returns to %08X", f.at, f.returns_to);
}

}  // namespace kernel

// the next build reads it (cmake/XexRecomp.cmake)
static void RecordMissed(uint32_t target) {
    const dispatch::Module* m = ModuleAt(target);
    std::ofstream f(app::ExeDir() / "missed.txt", std::ios::app);
    f << std::hex << (m ? m->entry : g_entry) << " " << target << "\n";
    LOGE("%08X is in missed.txt now, build again to recompile it", target);
}

void ppc_icall(PPCContext& ctx, uint8_t* base, uint32_t target) {
    if (PPCFunc* f = dispatch::Find(target)) return f(ctx, base);
    if (PPCFunc* f = HostThunkFn(target)) return f(ctx, base);
    LOGE("indirect call to %08X has no recompiled function (lr %08X)", target, uint32_t(ctx.lr));
    if (dispatch::InCode(target)) RecordMissed(target);
    ppc_trap(ctx, target, "indirect call to unknown code");
}

void ppc_jump_ctr(PPCContext& ctx, uint8_t* base) { ppc_icall(ctx, base, uint32_t(ctx.ctr)); }

void ppc_trap(PPCContext& ctx, uint32_t va, const char* what) {
    LOGE("guest trap at %08X: %s", va, what);
    kernel::LogGuestStack(ctx, 32);
    logx::Flush();
    __debugbreak();
    std::abort();
}

void ppc_debug_print(uint8_t* base, uint32_t text, uint32_t size) {
    std::string_view s(reinterpret_cast<const char*>(base + text), size);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == '\0')) s.remove_suffix(1);
    LOGR("DbgPrint: %.*s", int(s.size()), s.data());
}

void ppc_trace(PPCContext& ctx, uint32_t va, bool entry) {
    if (!entry) {
        LOGR("trace %08X returned %08llX", va, (unsigned long long)ctx.r[3]);
        return;
    }
    LOGR("trace %08X from %08X (%08X, %08X, %08X, %08X)", va, uint32_t(ctx.lr), uint32_t(ctx.r[3]), uint32_t(ctx.r[4]),
         uint32_t(ctx.r[5]), uint32_t(ctx.r[6]));
}

void ppc_syscall(PPCContext& ctx, uint8_t*) { ppc_trap(ctx, uint32_t(ctx.lr), "sc in title code"); }

void ppc_note(const char* what) { LOGR("note: %s", what); }

// reported once each
static void ReportSpr(const char* access, uint32_t spr) {
    static std::mutex lock;
    static std::set<uint32_t> seen;
    std::lock_guard<std::mutex> guard(lock);
    if (seen.insert(spr).second) LOGR("%s of SPR %u ignored", access, spr);
}

constexpr uint32_t kSprPir = 1023;

uint64_t ppc_mfspr(PPCContext&, uint32_t spr) {
    if (spr == kSprPir) return kernel::CurrentProcessor();
    ReportSpr("mfspr", spr);
    return 0;
}

void ppc_mtspr(PPCContext&, uint32_t spr, uint64_t) { ReportSpr("mtspr", spr); }

// 50 MHz time base
constexpr uint64_t kTimebaseHz = 50000000;

uint64_t ppc_timebase() {
    auto ns = uint64_t(kernel::GuestNs());
    uint64_t sec = ns / 1000000000ull;
    uint64_t rem = ns % 1000000000ull;
    return sec * kTimebaseHz + rem * kTimebaseHz / 1000000000ull;
}

// FPSCR RN/NI to MXCSR RC/FTZ/DAZ
void ppc_fpscr_changed(PPCContext& ctx) {
    constexpr uint32_t kRounding[] = {0x0000, 0x6000, 0x4000, 0x2000};
    constexpr uint32_t kRoundingMask = 0x6000;
    constexpr uint32_t kFlush = 0x8040;
    constexpr uint32_t kFpscrNi = 0x4;
    uint32_t csr = _mm_getcsr() & ~(kRoundingMask | kFlush);
    csr |= kRounding[ctx.fpscr & 3];
    if (ctx.fpscr & kFpscrNi) csr |= kFlush;
    _mm_setcsr(csr);
}
