#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

#include "cpu/ppc_context.h"

// Recompiled code tables: bodies, imports, host callbacks
namespace dispatch {

bool Load(const std::filesystem::path& dll);
void Init();
uint32_t EntryPoint();
bool InCode(uint32_t va);
PPCFunc* Find(uint32_t guest);
PPCFunc* Body(uint32_t index);
const PPCResumePoint* ResumePoint(uint32_t at);  // null when no exception goes on there
uint32_t Symbol(uint32_t index);
PPCFunc* const* Table();
PPCFunc* const* Imports();
uint32_t HostThunk(PPCFunc* fn);

// a title DLL recompiled into a host DLL, never unloaded
struct Module {
    uint32_t entry = 0;
    uint32_t lo = 0;
    uint32_t hi = 0;
    std::vector<PPCFunc*> table;  // one slot per code word
    bool Has(uint32_t va) const { return va >= lo && va < hi; }
};
const Module* LoadModule(const std::filesystem::path& dll);  // null when it is missing or not one
bool Activate(const Module& module);  // its functions are found from now on
void Deactivate(const Module& module);

// XDK layout values by key
constexpr uint32_t kMaxLayoutKeys = 256;
extern uint32_t g_layout[kMaxLayoutKeys];
inline const uint32_t& Layout(uint32_t index) { return g_layout[index]; }

}  // namespace dispatch
