#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "gpu/shaders.h"

// HLSL to DXIL/SPIR-V via dxcompiler.dll, or DXBC via d3dcompiler
namespace gpu {

bool CompileHlsl(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& code,
                 ShaderTarget target = ShaderTarget::Dxil);
// false when the compiler is needed
bool FindHlsl(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& code,
              ShaderTarget target = ShaderTarget::Dxil);

struct HlslKey {
    uint64_t key = 0;
    uint64_t check = 0;
};
HlslKey KeyHlsl(const std::string& hlsl, const wchar_t* profile);
bool FindDxil(const HlslKey& k, std::vector<uint8_t>& code, ShaderTarget target = ShaderTarget::Dxil);

void Post(std::function<void()> job, bool first = false);
// idle work, never in the way of a draw
void PostIdle(std::function<void()> job);

using Wanted = std::atomic<uint64_t>;
void Want(Wanted& wanted);
void PostShader(std::function<void()> job, const Wanted& wanted, bool later);
// while the title waits on builds (loading screen): more cores
void BoostBuilds(uint32_t ms);

// 0 when none
uint64_t ShaderCacheBytes(ShaderTarget target);
std::filesystem::path ShareDir();

uint64_t Hash64(const void* data, size_t n, uint64_t seed = 0);

}  // namespace gpu
