#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/log.h"
#include "cpu/ppc_ops.h"
#include "kernel/memory.h"
#include "xex/xex.h"

namespace kernel {

enum : uint32_t {
    kSuccess = 0x00000000,
    kWait0 = 0x00000000,
    kAbandoned = 0x00000080,
    kUserApc = 0x000000C0,
    kAlerted = 0x00000101,
    kTimeout = 0x00000102,
    kPending = 0x00000103,
    kObjectNameExists = 0x40000000,
    kNoMoreFiles = 0x80000006,
    kUnsuccessful = 0xC0000001,
    kNotImplemented = 0xC0000002,
    kInvalidHandle = 0xC0000008,
    kInvalidParameter = 0xC000000D,
    kNoSuchFile = 0xC000000F,
    kEndOfFile = 0xC0000011,
    kNoMemory = 0xC0000017,
    kAccessDenied = 0xC0000022,
    kBufferTooSmall = 0xC0000023,
    kObjectTypeMismatch = 0xC0000024,
    kObjectNameInvalid = 0xC0000033,
    kObjectNameNotFound = 0xC0000034,
    kObjectNameCollision = 0xC0000035,
    kObjectPathNotFound = 0xC000003A,
    kMutantNotOwned = 0xC0000046,
    kSemaphoreLimitExceeded = 0xC0000047,
    kInvalidImageFormat = 0xC000007B,
    kNotADirectory = 0xC0000103,
    kFileIsADirectory = 0xC00000BA,
    kNotSupported = 0xC00000BB,
    kDeviceNotConnected = 0xC000009D,
    kCannotDelete = 0xC0000121,
    kDllInitFailed = 0xC0000142,
};

extern uint8_t* g_base;

inline uint8_t R8(uint32_t va) { return g_base[va]; }
inline void W8(uint32_t va, uint8_t v) { g_base[va] = v; }
inline uint16_t R16(uint32_t va) { return ppc_ld16(g_base + va); }
inline void W16(uint32_t va, uint16_t v) { ppc_st16(g_base + va, v); }
inline uint32_t R32(uint32_t va) { return ppc_ld32(g_base + va); }
inline void W32(uint32_t va, uint32_t v) { ppc_st32(g_base + va, v); }
inline uint64_t R64(uint32_t va) { return ppc_ld64(g_base + va); }
inline void W64(uint32_t va, uint64_t v) { ppc_st64(g_base + va, v); }
inline void* HostPtr(uint32_t va) { return g_base + va; }

// atomic as lwarx/stwcx. see it
inline uint32_t AtomicAdd32(uint32_t va, int32_t delta) {
    auto* p = static_cast<uint32_t*>(HostPtr(va));
    uint32_t old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    for (;;) {
        uint32_t want = __builtin_bswap32(__builtin_bswap32(old) + uint32_t(delta));
        if (__atomic_compare_exchange_n(p, &old, want, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
            return __builtin_bswap32(want);
    }
}

inline bool AtomicCompareSwap32(uint32_t va, uint32_t expected, uint32_t desired) {
    auto* p = static_cast<uint32_t*>(HostPtr(va));
    uint32_t want = __builtin_bswap32(expected);
    return __atomic_compare_exchange_n(p, &want, __builtin_bswap32(desired), false, __ATOMIC_SEQ_CST,
                                       __ATOMIC_SEQ_CST);
}

inline void AtomicStore32(uint32_t va, uint32_t v) {
    __atomic_store_n(static_cast<uint32_t*>(HostPtr(va)), __builtin_bswap32(v), __ATOMIC_SEQ_CST);
}

std::string ReadAnsiString(uint32_t str);
std::string ReadCString(uint32_t va, size_t max = 4096);

// first: the format's argument, its values follow
std::string FormatGuest(PPCContext& ctx, uint32_t first);

// r3-r10, then stack slots at r1 + 0x54
constexpr uint32_t kRegisterArgs = 8;
constexpr uint32_t kFirstStackArg = 0x54;
constexpr uint32_t kStackSlot = 8;
struct Args {
    PPCContext& ctx;
    uint32_t operator[](uint32_t i) const {
        if (i < kRegisterArgs) return uint32_t(ctx.r[3 + i]);
        return R32(uint32_t(ctx.r[1]) + kFirstStackArg + (i - kRegisterArgs) * kStackSlot);
    }
    uint64_t Wide(uint32_t i) const { return ctx.r[3 + i]; }
    double Float(uint32_t i) const { return ctx.f[1 + i]; }
};

// returns r3
uint64_t CallGuest(PPCContext& ctx, uint32_t fn, const uint32_t* args, size_t count);
inline uint64_t CallGuest(PPCContext& ctx, uint32_t fn, std::initializer_list<uint32_t> args) {
    return CallGuest(ctx, fn, args.begin(), args.size());
}

enum class Library : uint8_t { Kernel, Xam, Xbdm, Unknown };
Library LibraryFromName(const char* name);

using ExportFn = PPCFunc*;
void RegisterExport(Library lib, uint32_t ordinal, ExportFn fn);
uint32_t RegisterData(Library lib, uint32_t ordinal, uint32_t size);
ExportFn FindExport(Library lib, uint32_t ordinal);
// 0 if missing
uint32_t ExportAddress(Library lib, uint32_t ordinal);

enum class ObjType : uint8_t { Event, Semaphore, Mutant, Timer, Thread, File, SymLink, Device, Queue, Other };

struct Waiter;

struct Object {
    ObjType type;
    uint32_t guest = 0;
    // under the dispatcher lock
    int32_t signal = 0;
    int32_t limit = 0;
    bool notification = false;
    uint32_t owner = 0;
    uint32_t recursion = 0;
    std::vector<Waiter*> waiters;
    std::string name;
    explicit Object(ObjType t) : type(t) {}
    virtual ~Object() = default;
};
using ObjectRef = std::shared_ptr<Object>;

uint32_t NewHandle(ObjectRef obj);
ObjectRef FromHandle(uint32_t handle);
bool CloseHandle(uint32_t handle);
uint32_t DuplicateHandle(uint32_t handle);
ObjectRef FromPointer(uint32_t guest);  // created on first use
void Bind(ObjectRef obj, uint32_t guest);
ObjectRef FindNamed(const std::string& name);
void AddNamed(const std::string& name, ObjectRef obj);

std::mutex& DispatchLock();
void SignalChanged();  // caller holds the lock
void SetSignal(Object& o, int32_t v);
uint32_t Wait(const std::vector<ObjectRef>& objs, bool wait_all, int64_t timeout_100ns, bool alertable);
int32_t SetEvent(Object& o);
int32_t ResetEvent(Object& o);
int32_t PulseEvent(Object& o);  // releases the threads that wait now and leaves the event cleared
int32_t ReleaseSemaphore(Object& o, int32_t count, uint32_t& status);
int32_t ReleaseMutant(Object& o, uint32_t& status);
int64_t Now100ns();                     // 100 ns since 1601
int64_t GuestNs();                      // stops while held
void HoldGuestTime(bool held);
int64_t ToDeadline(int64_t due_100ns);
void InitDpc(uint32_t dpc, uint32_t routine, uint32_t context);  // as KeInitializeDpc
void QueueDpc(uint32_t dpc, uint32_t arg1, uint32_t arg2);
struct Thread;
struct TimerApc {
    std::shared_ptr<Thread> thread;
    uint32_t routine = 0;
    uint32_t context = 0;
};
void SetTimer(ObjectRef timer, int64_t due, int32_t period_ms, uint32_t dpc, TimerApc apc = {});
bool CancelTimer(Object& timer);

// one host thread per guest thread, PCR in r13
struct Thread : Object {
    uint32_t id = 0;
    uint32_t pcr = 0;
    uint32_t kthread = 0;
    uint32_t stack_top = 0;
    uint32_t stack_size = 0;
    uint32_t tls = 0;
    uint32_t exit_code = 0;
    std::atomic<uint8_t> processor{0};
    std::atomic<int> priority{0};  // steps over the title's normal
    std::atomic<int> suspend{0};
    std::mutex apc_lock;
    std::deque<std::array<uint32_t, 4>> apcs;
    std::condition_variable resume_cv;
    std::vector<uint32_t> tls_slots;
    PPCContext* ctx = nullptr;
    std::atomic<void*> host{nullptr};
    Thread() : Object(ObjType::Thread) {}
};
using ThreadRef = std::shared_ptr<Thread>;

struct ThreadStart {
    uint32_t stack_size = 0;
    uint32_t system_routine = 0;
    uint32_t start_routine = 0;
    uint32_t start_context = 0;
    uint8_t processor = 0;
    bool suspended = false;
};

Thread* Current();
ThreadRef CurrentRef();
void SetTlsTemplate(uint32_t raw_data, uint32_t raw_size, uint32_t data_size);
ThreadRef CreateThread(const ThreadStart& start);
void StartThread(ThreadRef t);
void StartHostThread(const char* name, std::function<void(PPCContext&)> fn);
void RunDpcs(PPCContext& ctx);
[[noreturn]] void ExitThread(uint32_t code);
void Resume(Thread& t);
uint32_t Suspend(Thread& t);
void SuspendPoint();
void SetProcessor(Thread& t, uint8_t processor);
void SleepHost(int64_t ns);
// above normal for threads a frame waits on
void RaiseFrameThread();
void SetPriority(Thread& t, int priority);
void UseHostCores();
uint32_t HostCoreCount();
bool RunApcs(Thread& t);
void QueueApc(Thread& t, uint32_t routine, uint32_t a1, uint32_t a2, uint32_t a3);
std::vector<ThreadRef> Threads();
std::vector<ObjectRef> WaitsOn(const Thread& t);  // what its kernel wait blocks on, empty while it runs

// console paths to host folders or the disc image
void MountDefaults(const std::string& game_dir, const std::string& data_dir);
bool CreateSymbolicLink(const std::string& link, const std::string& target);
void MountDiscOverlay(const std::string& folder, const std::string& host);
void MountFolder(const std::string& console, const std::string& host);
void CloseFilesIn(const std::string& host);
inline constexpr char kContentInfo[] = ".content";
bool DeleteSymbolicLink(const std::string& link);
std::string QuerySymbolicLink(const std::string& link);
std::string ResolvePath(const std::string& console_path, uint32_t root_handle);
const std::string& DataDir();
bool ReadGameFile(const std::string& console_path, std::vector<uint8_t>& out);

void InitKernelData(const xex::Image& img);
constexpr uint32_t kCriticalSectionSize = 0x1C;
void InitCriticalSection(uint32_t cs);
void PutTitleModule(const xex::Image& img);  // the module XexExecutableModuleHandle points at
void BindImportVariables(const xex::Image& img);
uint32_t XexHeaderField(uint32_t key);  // 0 when absent

// loads, patches and starts the image
bool Boot(const std::vector<uint8_t>& xex, const std::vector<uint8_t>& update, const std::string& xex_name,
          const std::string& game_dir, const std::string& data_dir);
const xex::Image& LoadedImage();
bool TitleUpdated();
[[noreturn]] void Shutdown(int code);
// starts another executable (app::HandOver)
[[noreturn]] void Relaunch(const char* exe);
bool ExecutableExists(const char* exe);
inline std::atomic<bool> g_relaunching{false};

struct GuestFrame {
    uint32_t at;
    uint32_t returns_to;
};
std::vector<GuestFrame> GuestStack(const PPCContext& ctx, int frames);
void LogGuestStack(PPCContext& ctx, int frames);
void WriteState(const std::filesystem::path& dir);  // F3: threads.txt, memory.txt and memory.bin
uint32_t CurrentProcessor();  // 0 to 5

}  // namespace kernel
