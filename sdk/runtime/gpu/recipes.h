#pragma once
#include <algorithm>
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
#include "gpu/state.h"
#include "gpu/target.h"

// Recipes: pipelines rebuilt ahead on the next start
namespace gpu {

struct RecipeState {
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t color_control = 0;
    uint32_t depth_control = 0;  // 0 without a depth target
    uint32_t stencil = 0;
    uint32_t su_mode = 0;
    float poly_offset[2] = {};  // slope per title pixel, constant
    uint32_t colors[4] = {};  // DXGI_FORMAT; 0 none
    uint32_t depth = 0;
    uint32_t samples = 1;  // 2: the title multisamples, the setting says how much
    uint32_t topology = 0;  // 1 points, 2 lines, 3 triangles
    uint32_t strip_cut = 0;  // strips restart at all-ones index
    uint32_t flags = 0;
};
static_assert(sizeof(RecipeState) == 80, "hashed and written as bytes: no padding");
enum : uint32_t { kRecipePipeline = 1 };

// by the title, whatever the setting
template <class B>
bool Multisampled(const B& b) {
    const TargetBase* t = b.rt ? b.rt : b.ds;
    return t && t->surface.samples > 1;
}

// a draw's states without the player's render scale and MSAA
template <class K, class B>
RecipeState RecipeOf(const State& s, const K& k, const B& b, uint32_t topology, bool strip_cut) {
    RecipeState r;
    std::copy(std::begin(k.blend), std::end(k.blend), r.blend);
    r.color_mask = k.color_mask;
    r.color_control = k.color_control;
    r.depth_control = k.depth_control;
    r.stencil = k.stencil;
    r.su_mode = k.su_mode;
    if (k.su_mode >> 11 & 3) {
        r.poly_offset[0] = s.RegF(kPaSuPolyOffsetFrontScale) / 16;
        r.poly_offset[1] = s.RegF(kPaSuPolyOffsetFrontScale + 1);
    }
    for (uint32_t i = 0; i < 4; i++) r.colors[i] = b.color[i] ? uint32_t(b.color[i]->fmt) : 0;
    r.depth = b.ds != nullptr;
    r.samples = Multisampled(b) ? 2 : 1;
    r.topology = topology;
    r.strip_cut = strip_cut;
    r.flags = kRecipePipeline;
    return r;
}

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

    struct Set {
        std::vector<Recipe> recipes;
        std::vector<Built> built;
        std::vector<std::pair<size_t, size_t>> uses;  // each recipe's shaders in built, SIZE_MAX without a pixel shader
        size_t compiled = 0;

        const std::vector<uint8_t>& Vs(size_t i) const { return built[uses[i].first].code; }
        const std::vector<uint8_t>* Ps(size_t i) const {
            return uses[i].second == SIZE_MAX ? nullptr : &built[uses[i].second].code;
        }
        // its shaders compiled and its states known
        bool Whole(size_t i) const {
            return (recipes[i].state.flags & kRecipePipeline) && !Vs(i).empty() && !(Ps(i) && Ps(i)->empty());
        }
    };

    static Recipes& Shared();
    std::vector<Recipe> Load(ShaderTarget target);
    Set Build(ShaderTarget target, const Runner& run);
    void Record(const Shader* vs, const ShaderOptions& vs_opt, const Shader* ps, const ShaderOptions* ps_opt,
                const RecipeState& state);

private:
    struct Microcode {
        ShaderStage stage;
        std::vector<uint32_t> code;
    };
    void ReadEmbedded();
    void ReadFiles();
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
// missing: only what the caches lack
std::vector<SourceBuild> SourceBuilds(ShaderTarget target, unsigned threads, bool missing);
bool RunSourceBuild(const SourceBuild& b);
bool SourcesPrepared(ShaderTarget target);
void MarkSourcesPrepared(ShaderTarget target);

}  // namespace gpu
