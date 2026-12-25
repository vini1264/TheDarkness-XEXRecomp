// Modules a title names: its image, system libraries, DLLs
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <mutex>

#include "app/app.h"
#include "cpu/dispatch.h"
#include "kernel/exports.h"

namespace kernel {

namespace {

KERNEL_DATA(0x193, XexExecutableModuleHandle, 4);

// LDR_DATA_TABLE_ENTRY, which a module handle points at
constexpr uint32_t kLdrSize = 0x100;
constexpr uint32_t kLdrDllBase = 0x18;
constexpr uint32_t kLdrImageSize = 0x20;
constexpr uint32_t kLdrXexHeaderBase = 0x58;

uint32_t g_title_module = 0;

uint32_t HeaderOf(uint32_t module) { return R32(module + kLdrXexHeaderBase); }

uint32_t NewModule(const xex::Image& img) {
    uint32_t header = mem::AllocSystem(uint32_t(img.header.size()), 16);
    std::memcpy(HostPtr(header), img.header.data(), img.header.size());
    uint32_t module = mem::AllocSystem(kLdrSize, 16);
    W32(module + kLdrDllBase, img.base);
    W32(module + kLdrImageSize, uint32_t(img.memory.size()));
    W32(module + kLdrXexHeaderBase, header);
    return module;
}

void FreeModule(uint32_t module) {
    mem::FreeSystem(HeaderOf(module));
    mem::FreeSystem(module);
}

// low byte 0: value, 1: its address, else an offset
uint32_t HeaderField(uint32_t base, uint32_t key) {
    constexpr uint32_t kHeaderCount = 0x14;
    constexpr uint32_t kHeaderList = 0x18;
    uint32_t count = R32(base + kHeaderCount);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t entry = base + kHeaderList + i * 8;
        if (R32(entry) != key) continue;
        uint32_t words = key & 0xFF;
        if (words == 1) return entry + 4;
        return words ? base + R32(entry + 4) : R32(entry + 4);
    }
    return 0;
}

}  // namespace

void PutTitleModule(const xex::Image& img) {
    g_title_module = NewModule(img);
    W32(kdata_XexExecutableModuleHandle, g_title_module);
}

uint32_t XexHeaderField(uint32_t key) { return HeaderField(HeaderOf(g_title_module), key); }

// (header base, key)
KERNEL_EXPORT(0x12B, RtlImageXexHeaderField) { return HeaderField(a[0], a[1]); }

namespace {

// recursive: a DLL's entry point may load another
std::recursive_mutex g_lock;

// none for xbdm: titles see no debug monitor
uint32_t LibraryModule(Library lib) {
    static uint32_t modules[2] = {};
    if (lib != Library::Kernel && lib != Library::Xam) return 0;
    uint32_t& m = modules[uint32_t(lib)];
    if (!m) m = mem::AllocSystem(kLdrSize, 16);
    return m;
}

Library ModuleLibrary(uint32_t handle) {
    if (handle && handle == LibraryModule(Library::Kernel)) return Library::Kernel;
    if (handle && handle == LibraryModule(Library::Xam)) return Library::Xam;
    return Library::Unknown;
}

// a DLL of the title's own
struct TitleDll {
    std::string path;  // as FileKey writes it
    uint32_t handle = 0;
    uint32_t base = 0;
    uint32_t size = 0;
    uint32_t entry = 0;
    uint32_t exports = 0;
    uint32_t loads = 0;
    const dispatch::Module* code = nullptr;
};
std::vector<TitleDll> g_dlls;

constexpr uint32_t kProcessDetach = 0;
constexpr uint32_t kProcessAttach = 1;

// lower case, forward slashes
std::string FileKey(std::string path) {
    for (char& c : path) c = c == '\\' ? '/' : char(std::tolower(uint8_t(c)));
    return path;
}

TitleDll* DllByHandle(uint32_t handle) {
    auto it = std::find_if(g_dlls.begin(), g_dlls.end(), [&](const TitleDll& d) { return d.handle == handle; });
    return it == g_dlls.end() ? nullptr : &*it;
}

TitleDll* DllByPath(const std::string& path) {
    auto it = std::find_if(g_dlls.begin(), g_dlls.end(), [&](const TitleDll& d) { return d.path == path; });
    return it == g_dlls.end() ? nullptr : &*it;
}

// by file name alone, as XexGetModuleHandle is asked
uint32_t DllByName(const std::string& name) {
    for (const TitleDll& d : g_dlls)
        if (std::filesystem::path(d.path).filename() == FileKey(name)) return d.handle;
    return 0;
}

bool Overlaps(const xex::Image& img) {
    auto hit = [&](const TitleDll& d) { return img.base < d.base + d.size && d.base < img.base + img.memory.size(); };
    return std::any_of(g_dlls.begin(), g_dlls.end(), hit);
}

uint32_t CallEntry(PPCContext& ctx, const TitleDll& dll, uint32_t reason) {
    return uint32_t(CallGuest(ctx, dll.entry, {dll.handle, reason, 0}));
}

void Remove(uint32_t handle) {
    TitleDll dll = *DllByHandle(handle);
    dispatch::Deactivate(*dll.code);
    mem::ReleaseImage(dll.base);
    FreeModule(handle);
    g_dlls.erase(g_dlls.begin() + (DllByHandle(handle) - g_dlls.data()));
}

// null, logged, when there is none
const dispatch::Module* CodeFor(const std::string& path, const xex::Image& img) {
    std::string name = std::filesystem::path(path).stem().string() + ".dll";
    const dispatch::Module* code = dispatch::LoadModule(app::ExeDir() / "modules" / name);
    if (!code) LOGE("XexLoadImage %s: no modules\\%s, list it in the config's [xex] modules", path.c_str(), name.c_str());
    else if (code->entry != img.entry) LOGE("XexLoadImage %s: modules\\%s is another build's", path.c_str(), name.c_str());
    return code && code->entry == img.entry ? code : nullptr;
}

// the image into guest memory, its code found and its entry point told
uint32_t LoadDll(PPCContext& ctx, const std::string& path, uint32_t& handle) {
    if (TitleDll* loaded = DllByPath(path)) {
        loaded->loads++;
        handle = loaded->handle;
        return kSuccess;
    }
    std::vector<uint8_t> file;
    if (!ReadGameFile(path, file)) return kObjectNameNotFound;
    xex::Image img;
    std::string error;
    if (!img.Load(file, error)) {
        LOGE("XexLoadImage %s: %s", path.c_str(), error.c_str());
        return kInvalidImageFormat;
    }
    const dispatch::Module* code = CodeFor(path, img);
    if (!code) return kInvalidImageFormat;
    if (Overlaps(img)) {
        LOGE("XexLoadImage %s: another DLL is loaded at %08X", path.c_str(), img.base);
        return kNoMemory;
    }
    if (img.tls.data_size) LOGE("XexLoadImage %s: its static TLS is not set up", path.c_str());
    if (!dispatch::Activate(*code)) return kNoMemory;
    mem::ReserveImage(img.base, uint32_t(img.memory.size()));
    std::memcpy(HostPtr(img.base), img.memory.data(), img.memory.size());
    BindImportVariables(img);
    handle = NewModule(img);
    g_dlls.push_back({path, handle, img.base, uint32_t(img.memory.size()), img.entry, img.exports, 1, code});
    LOGR("XexLoadImage %s: base %08X, entry %08X", path.c_str(), img.base, img.entry);
    if (CallEntry(ctx, TitleDll(g_dlls.back()), kProcessAttach)) return kSuccess;
    LOGE("XexLoadImage %s: its entry point failed", path.c_str());
    Remove(handle);
    handle = 0;
    return kDllInitFailed;
}

void UnloadDll(PPCContext& ctx, TitleDll& dll) {
    if (--dll.loads) return;
    TitleDll leaving = dll;
    CallEntry(ctx, leaving, kProcessDetach);
    LOGR("XexUnloadImage %s", leaving.path.c_str());
    Remove(leaving.handle);
}

// offset from the image base, 0 for a gap
uint32_t DllExport(const TitleDll& dll, uint32_t ordinal) {
    constexpr uint32_t kMagic = 0x48000000;
    constexpr uint32_t kCount = 0x24;
    constexpr uint32_t kFirstOrdinal = 0x28;
    constexpr uint32_t kOffsets = 0x2C;
    if (!dll.exports || R32(dll.exports) != kMagic) return 0;
    uint32_t index = ordinal - R32(dll.exports + kFirstOrdinal);
    if (index >= R32(dll.exports + kCount)) return 0;
    uint32_t offset = R32(dll.exports + kOffsets + index * 4);
    return offset ? dll.base + offset : 0;
}

// no name, or no system library's
uint32_t ModuleByName(const std::string& name) {
    if (name.empty()) return g_title_module;
    Library lib = LibraryFromName(name.c_str());
    if (lib != Library::Unknown) return LibraryModule(lib);
    if (uint32_t dll = DllByName(name)) return dll;
    bool image = name.size() > 4 && name.compare(name.size() - 4, 4, ".xex") == 0;
    return image ? g_title_module : 0;
}

}  // namespace

// (name, handle out)
KERNEL_EXPORT(0x195, XexGetModuleHandle) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    std::string name = a[0] ? ReadCString(a[0]) : std::string();
    uint32_t handle = ModuleByName(name);
    if (a[1]) W32(a[1], handle);
    if (!handle) LOGR("XexGetModuleHandle %s: no such module", name.c_str());
    return handle ? kSuccess : kObjectNameNotFound;
}

// (module, name, address out, size out)
KERNEL_EXPORT(0x196, XexGetModuleSection) {
    constexpr uint32_t kResourceInfo = 0x2FF;
    constexpr uint32_t kResourceBytes = 16;  // name, address, size
    constexpr uint32_t kNameBytes = 8;
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    std::string name = ReadCString(a[1], kNameBytes);
    bool image = a[0] && ModuleLibrary(a[0]) == Library::Unknown;
    uint32_t info = image ? HeaderField(HeaderOf(a[0]), kResourceInfo) : 0;
    uint32_t end = info ? info + R32(info) : 0;
    for (uint32_t e = info + 4; info && e + kResourceBytes <= end; e += kResourceBytes) {
        if (ReadCString(e, kNameBytes) != name) continue;
        if (a[2]) W32(a[2], R32(e + kNameBytes));
        if (a[3]) W32(a[3], R32(e + kNameBytes + 4));
        return kSuccess;
    }
    LOGR("XexGetModuleSection %08X %s: no such section", a[0], name.c_str());
    return kObjectNameNotFound;
}

// (name, flags, minimum version, handle out)
KERNEL_EXPORT(0x199, XexLoadImage) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    std::string name = a[0] ? ReadCString(a[0]) : std::string();
    uint32_t out = a[3];
    uint32_t handle = LibraryModule(LibraryFromName(name.c_str()));
    uint32_t status = handle ? kSuccess : LoadDll(ctx, FileKey(name), handle);
    if (out) W32(out, handle);
    if (status) LOGR("XexLoadImage %s: failed with %08X", name.c_str(), status);
    return status;
}

// (module): a system library stays loaded
KERNEL_EXPORT(0x1A1, XexUnloadImage) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (ModuleLibrary(a[0]) != Library::Unknown) return kSuccess;
    if (TitleDll* dll = DllByHandle(a[0])) {
        UnloadDll(ctx, *dll);
        return kSuccess;
    }
    LOGR("XexUnloadImage %08X: no such module", a[0]);
    return kInvalidHandle;
}

// (module, ordinal, address out)
KERNEL_EXPORT(0x197, XexGetProcedureAddress) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    const TitleDll* dll = DllByHandle(a[0]);
    uint32_t address = dll ? DllExport(*dll, a[1]) : ExportAddress(ModuleLibrary(a[0]), a[1]);
    if (a[2]) W32(a[2], address);
    if (!address) LOGR("XexGetProcedureAddress %08X ordinal 0x%X: not found", a[0], a[1]);
    return address ? kSuccess : kObjectNameNotFound;
}

// (path ANSI_STRING, buffer, size): another image's headers
KERNEL_EXPORT(0x19B, XexLoadImageHeaders) {
    constexpr uint32_t kSecurityInfo = 0x10;
    std::string path = ReadAnsiString(a[0]);
    std::vector<uint8_t> file;
    if (!ReadGameFile(path, file)) return kObjectNameNotFound;
    xex::Image img;
    std::string error;
    if (!img.Load(file, error)) return kInvalidImageFormat;
    if (img.header.size() > a[2]) return kBufferTooSmall;
    std::memcpy(HostPtr(a[1]), img.header.data(), img.header.size());
    W32(a[1] + kSecurityInfo, a[1] + R32(a[1] + kSecurityInfo));
    return kSuccess;
}

// 11: cache: links to the disk itself, a host folder here
KERNEL_EXPORT(0x194, XexCheckExecutablePrivilege) {
    constexpr uint32_t kPlainUtilityDrive = 11;
    constexpr uint32_t kTwoUtilityDrives = 23;
    constexpr uint32_t kSystemFlags = 0x00030000;
    if (a[0] == kPlainUtilityDrive) return 1;
    if (a[0] == kTwoUtilityDrives) return XexHeaderField(kSystemFlags) >> kTwoUtilityDrives & 1;
    LOGR("XexCheckExecutablePrivilege %u", a[0]);
    return 0;
}

}  // namespace kernel
