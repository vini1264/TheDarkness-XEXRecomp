#pragma once
#include <cstdint>
#include <filesystem>

#include "cpu/ppc_context.h"

// Recompiled code tables: bodies, imports, host callbacks
namespace dispatch {

#ifdef _WIN32
bool Load(const std::filesystem::path& dll);
#endif
void Init();
uint32_t EntryPoint();
bool InCode(uint32_t va);
PPCFunc* Find(uint32_t guest);
PPCFunc* Body(uint32_t index);
uint32_t Symbol(uint32_t index);
PPCFunc* const* Table();
PPCFunc* const* Imports();
uint32_t HostThunk(PPCFunc* fn);

// XDK layout values by key
constexpr uint32_t kMaxLayoutKeys = 256;
extern uint32_t g_layout[kMaxLayoutKeys];
inline const uint32_t& Layout(uint32_t index) { return g_layout[index]; }

}  // namespace dispatch
