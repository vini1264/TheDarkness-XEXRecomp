#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/recipes.h"

// The shaders and recipes built into the executable: shader_cache.cpp, written by xex_shaders
namespace gpu {

// one shader in a cache, its code follows
struct ShaderRecord {
    uint64_t key;
    uint64_t check;
    uint32_t size;
    uint32_t sum;
};

struct EmbeddedShaders {
    const uint64_t* data = nullptr;  // packed records
    size_t packed = 0;
    size_t size = 0;
};

struct EmbeddedRecipe {
    uint64_t vs;
    uint64_t ps;
    uint32_t state;
    int8_t vpos_reg;
    bool alpha_test;
};

struct Embedded {
    EmbeddedShaders shaders[kShaderTargets];
    const RecipeState* states = nullptr;
    const EmbeddedRecipe* recipes = nullptr;
    size_t recipe_count = 0;
};
const Embedded& EmbeddedCache();

// LZ77 with an unlimited window: shaders repeat long runs of each other
std::vector<uint8_t> Pack(const std::vector<uint8_t>& data);
bool Unpack(const void* packed, size_t bytes, std::vector<uint8_t>& out, size_t size);

}  // namespace gpu
