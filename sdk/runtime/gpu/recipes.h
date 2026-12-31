#pragma once
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpu/compiler.h"
#include "gpu/shader_object.h"
#include "gpu/shaders.h"

// Recipes: pipelines rebuilt ahead on the next start
namespace gpu {

struct RecipeState {
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t color_control = 0;
    uint32_t depth_control = 0;  // 0 without a depth target
    uint32_t stencil = 0;
    uint32_t su_mode = 0;
    float poly_offset[2] = {};
    uint32_t colors[4] = {};  // DXGI_FORMAT; 0 none
    uint32_t depth = 0;
    uint32_t samples = 1;
    uint32_t topology = 0;  // 1 points, 2 lines, 3 triangles
    uint32_t strip_cut = 0;  // strips restart at all-ones index
    uint32_t flags = 0;
};
static_assert(sizeof(RecipeState) == 80, "hashed and written as bytes: no padding");
enum : uint32_t {
    kRecipePipeline = 1,
    kRecipeVulkanOnly = 2,
};

class Recipes {
public:
    struct Recipe {
        uint64_t vs = 0;
        uint64_t ps = 0;
        ShaderOptions vs_opt;
        ShaderOptions ps_opt;
        RecipeState state;
    };
    struct Built {
        uint64_t hash = 0;
        ShaderStage stage = ShaderStage::Vertex;
        const ShaderOptions* opt = nullptr;
        HlslKey key;
        std::vector<uint8_t> code;
    };
    using Runner = std::function<void(size_t count, const std::function<void(size_t)>& job)>;

    static Recipes& Shared();
    std::vector<Recipe> Load(ShaderTarget target);
    std::vector<Built> Build(const std::vector<Recipe>& recipes, ShaderTarget target, const Runner& run,
                             std::vector<std::pair<size_t, size_t>>& uses, size_t& compiled);
    void Record(const Shader* vs, const ShaderOptions& vs_opt, const Shader* ps, const ShaderOptions* ps_opt,
                const RecipeState& state);

private:
    struct Microcode {
        ShaderStage stage;
        std::vector<uint32_t> code;
    };
    void ReadEmbedded();
    void ReadFiles();
    void ReadOld(const wchar_t* suffix, uint32_t state_bytes,
                 const std::function<bool(const char* old, RecipeState& state)>& convert);
    void Add(Recipe r);
    void Write(const Recipe& r);
    void WriteMicrocode(uint64_t hash);

    bool read_ = false;
    std::vector<Recipe> recipes_;
    std::unordered_map<uint64_t, Microcode> microcode_;
    std::mutex lock_;
    std::ofstream recipes_file_;
    std::ofstream microcode_file_;
    std::unordered_set<uint64_t> recorded_;
    std::unordered_set<uint64_t> written_;
};

// Shaders from the game files, built ahead of time
void AddShaderSource(ShaderStage stage, const uint32_t* code, size_t dwords, int8_t vpos_reg);
void PrecompileSources(ShaderTarget target);

// before the game starts: build what the caches lack
struct SourceBuild {
    const char* renderer;
    ShaderTarget target;
    const wchar_t* profile;
    std::string hlsl;
};
std::vector<SourceBuild> SourceBuilds(unsigned threads, bool missing);  // missing: only what the caches lack
bool RunSourceBuild(const SourceBuild& b);
bool SourcesPrepared();
void MarkSourcesPrepared();

}  // namespace gpu
