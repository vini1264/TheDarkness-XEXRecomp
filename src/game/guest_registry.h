// Guest calls and engine registry helpers
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "cpu/dispatch.h"
#include "xdk/hle.h"

namespace guest_reg {

// registry node vtable slots
constexpr uint32_t kRegFindIndex = 0x64;
constexpr uint32_t kRegChildCount = 0x34;
constexpr uint32_t kRegChild = 0x40;
constexpr uint32_t kRegAddRef = 0x04;
constexpr uint32_t kRegRelease = 0x08;
constexpr uint32_t kRegDelete = 0x10;
constexpr uint32_t kRegAddChild = 0x78;
constexpr uint32_t kRegSetName = 0x88;
constexpr uint32_t kRegSetValue = 0x94;
constexpr uint32_t kRegDeleteChild = 0x80;
constexpr uint32_t kRegGetName = 0x1A8;
constexpr uint32_t kRegGetValue = 0x1B4;

constexpr uint32_t kRegSetInt = 0x9C;
constexpr uint32_t kRegSetFloat = 0xA0;
constexpr uint32_t kRegGetInt = 0x1B8;
constexpr uint32_t kRegGetFloat = 0x1BC;

// empty for wide strings
inline std::string Text(uint8_t* base, uint32_t object) {
    uint32_t data = kernel::R32(object + 4);
    if (!data) return {};
    if (kernel::R16(data) & 0xA000) return {};
    const char* s = reinterpret_cast<const char*>(base + data + 2);
    return std::string(s, strnlen(s, 256));
}

// Guest stack for calls, context restored after
struct Guest {
    PPCContext& ctx;
    uint8_t* base;
    const PPCContext saved;
    uint32_t scratch;  // 0x300 bytes for strings
    uint32_t used = 0;

    Guest(PPCContext& c, uint8_t* b) : ctx(c), base(b), saved(c) {
        ctx.r[1] = (ctx.r[1] - 0x400) & ~0xFull;
        scratch = uint32_t(ctx.r[1]) + 0x100;
    }
    ~Guest() { ctx = saved; }

    uint32_t Str(const char* s) {
        uint32_t n = uint32_t(std::strlen(s)) + 1, at = scratch + used;
        std::memcpy(base + at, s, n);
        used += (n + 7) & ~7u;
        return at;
    }
    void Release() { used = 0; }
    uint32_t Call(uint32_t address, uint64_t r3, uint64_t r4 = 0, uint64_t r5 = 0, uint64_t r6 = 0) {
        ctx.r[3] = r3;
        ctx.r[4] = r4;
        ctx.r[5] = r5;
        ctx.r[6] = r6;
        if (PPCFunc* f = dispatch::Find(address)) f(ctx, base);
        return uint32_t(ctx.r[3]);
    }
    double GetFloat(uint32_t node) {
        Call(kernel::R32(kernel::R32(node) + kRegGetFloat), node);
        return ctx.f[1];
    }
    void SetFloat(uint32_t node, double value) {
        ctx.f[1] = value;
        Call(kernel::R32(kernel::R32(node) + kRegSetFloat), node, 0, 6);
    }
    uint32_t Find(uint32_t node, const char* name) {
        uint32_t found = Call(SYM_Registry_Find, node, Str(name));
        Release();
        return found;
    }
    uint32_t Virtual(uint32_t object, uint32_t slot, uint64_t r4 = 0, uint64_t r5 = 0) {
        return Call(kernel::R32(kernel::R32(object) + slot), object, r4, r5);
    }
    std::string Value(uint32_t node, uint32_t slot = kRegGetValue) {
        uint32_t holder = uint32_t(ctx.r[1]) + 0x80;
        kernel::W32(holder, SYM_String_Vtable);
        kernel::W32(holder + 4, 0);
        Call(kernel::R32(kernel::R32(node) + slot), holder, node);
        std::string text = Text(base, holder);
        Call(SYM_String_Destroy, holder);
        return text;
    }
    void Console(const char* command) {
        uint32_t holder = uint32_t(ctx.r[1]) + 0x80;
        Call(SYM_String_Make, holder, Str(command));
        Call(SYM_Console_Run, holder, SYM_Console_Context, 0);
        Release();
    }
};

inline uint32_t NewChild(Guest& g, uint32_t parent, const char* name, const char* value) {
    uint32_t node = g.Call(SYM_Engine_Alloc, kernel::R32(SYM_Engine_Allocator), 0x20, 4);
    if (!node) return 0;
    kernel::W32(node, SYM_Registry_NodeVtable);
    kernel::W32(node + 4, 0x20000000);
    kernel::W32(node + 8, 0);
    kernel::W32(node + 12, 0);
    kernel::W32(node + 16, 0);
    g.Virtual(node, kRegAddRef);
    g.Virtual(node, kRegSetName, g.Str(name));
    if (value) g.Virtual(node, kRegSetValue, g.Str(value));
    g.Release();
    uint32_t holder = uint32_t(g.ctx.r[1]) + 0x80;
    kernel::W32(holder, node);
    g.Virtual(node, kRegAddRef);
    g.Virtual(parent, kRegAddChild, holder);
    g.Virtual(node, kRegRelease);  // one reference stays: never freed under a menu
    return node;
}

// writable deep copy (the menus' own trees are read-only)
inline uint32_t Copy(Guest& g, uint32_t source, uint32_t parent) {
    std::string name = g.Value(source, kRegGetName), value = g.Value(source);
    uint32_t node = NewChild(g, parent, name.c_str(), value.empty() ? nullptr : value.c_str());
    if (!node) return 0;
    uint32_t count = g.Virtual(source, kRegChildCount);
    for (uint32_t i = 0; i < count; i++) Copy(g, g.Virtual(source, kRegChild, i), node);
    return node;
}

inline bool HasText(Guest& g, uint32_t window, const char* text) {
    uint32_t count = g.Virtual(window, kRegChildCount);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t child = g.Virtual(window, kRegChild, i);
        if (g.Value(child, kRegGetName) == "TEXT" && g.Value(child).find(text) != std::string::npos) return true;
    }
    return false;
}

}  // namespace guest_reg
