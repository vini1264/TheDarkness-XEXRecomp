#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "gpu/shaders.h"

namespace d3d {

// every shader container in a game file
void ForEachShaderContainer(const std::vector<uint8_t>& file,
                            const std::function<void(gpu::ShaderStage, const std::vector<uint32_t>&, int8_t)>& f);
void AddShaderFiles(const std::function<bool(const char* path, std::vector<uint8_t>& out)>& read);

}  // namespace d3d
