#pragma once
// Shaders outlive the renderer: a swap keeps each renderer's data
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gpu/shaders.h"

namespace gpu {

struct ShaderHost {
    virtual ~ShaderHost() = default;
};

struct Shader {
    ShaderStage stage;
    std::vector<uint32_t> code;
    uint64_t hash = 0;
    ShaderInfo info;
    std::unique_ptr<ShaderHost> host[kShaderTargets];
};

Shader* NewShader(ShaderStage stage, const uint32_t* code, size_t dwords, std::string& hlsl);
void ForEachShader(const std::function<void(Shader&, const std::string& hlsl)>& f);

}  // namespace gpu
