#include "gpu/recipes.h"

#define NOMINMAX
#include <windows.h>
#include <dxgiformat.h>

#include <atomic>
#include <thread>
#include <chrono>
#include <deque>
#include <memory>
#include <cstring>
#include <filesystem>

#include "app/app.h"
#include "core/log.h"
#include "gpu/compiler.h"
#include "gpu/embedded.h"

namespace gpu {
namespace {

constexpr uint32_t kRecipeMagic = 0x33525058;
constexpr uint32_t kOldRecipeMagic = 0x32525058;
constexpr uint32_t kFirstRecipeMagic = 0x31525058;
constexpr uint32_t kMicrocodeMagic = 0x31434D58;

struct OldD3D12Key {
    uint64_t vs, ps;
    uint32_t rt_formats[4];
    uint32_t ds_format;
    uint32_t samples;
    uint32_t blend[4];
    uint32_t color_mask, color_control, depth_control, stencil, su_mode;
    float poly_offset[2];
    uint32_t topology, strip_cut, unused;
};
static_assert(sizeof(OldD3D12Key) == 96);
struct OldVulkanKey {
    uint64_t vs, ps;
    uint32_t blend[4];
    uint32_t color_mask, alpha_to_coverage;
    uint32_t colors[4];
    uint32_t depth, samples, topology, wireframe;
};
static_assert(sizeof(OldVulkanKey) == 72);

uint32_t FromVkFormat(uint32_t vk) {
    switch (vk) {
        case 0: return 0;
        case 37: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case 43: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        case 64: return DXGI_FORMAT_R10G10B10A2_UNORM;
        case 83: return DXGI_FORMAT_R16G16_FLOAT;
        case 100: return DXGI_FORMAT_R32_FLOAT;
        case 103: return DXGI_FORMAT_R32G32_FLOAT;
        case 97: return DXGI_FORMAT_R16G16B16A16_FLOAT;
        default: return DXGI_FORMAT_UNKNOWN;
    }
}

void AdaptOptions(ShaderOptions& o, ShaderTarget target) {
    o.sampler_heap = target == ShaderTarget::Dxil;
    if (target != ShaderTarget::Dxil) std::fill(std::begin(o.tex_flags), std::end(o.tex_flags), uint8_t(0));
}

struct MicrocodeRecord {
    uint64_t hash = 0;
    uint32_t stage = 0;
    uint32_t dwords = 0;
};

std::filesystem::path CacheFile(const wchar_t* name, const std::wstring& suffix) {
    return app::ExeDir() / "cache" / (name + suffix + L".bin");
}
std::filesystem::path StoreFile(const wchar_t* name) { return CacheDir() / (name + std::wstring(L"_all.bin")); }

std::vector<char> ReadAll(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::vector<char> bytes(size_t(f.tellg()));
    f.seekg(0);
    f.read(bytes.data(), std::streamsize(bytes.size()));
    return bytes;
}

uint32_t U32(const char* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

struct Source {
    ShaderStage stage;
    std::vector<uint32_t> code;
    int8_t vpos_reg;
};
std::mutex g_sources_lock;
std::deque<Source> g_sources;
std::unordered_set<uint64_t> g_source_keys;

}  // namespace

Recipes& Recipes::Shared() {
    static Recipes* r = new Recipes;  // never freed: build threads may record at exit
    return *r;
}

// under lock_
void Recipes::WriteMicrocode(uint64_t hash) {
    if (!microcode_file_.is_open() || !written_.insert(hash).second) return;
    const Microcode& m = microcode_.at(hash);
    MicrocodeRecord r{hash, uint32_t(m.stage), uint32_t(m.code.size())};
    microcode_file_.write(reinterpret_cast<const char*>(&r), sizeof(r));
    microcode_file_.write(reinterpret_cast<const char*>(m.code.data()), std::streamsize(m.code.size() * 4));
}

void Recipes::Add(Recipe r) {
    r.vs_opt.sampler_heap = r.ps_opt.sampler_heap = false;
    ClearRuntimeOptions(r.vs_opt);
    ClearRuntimeOptions(r.ps_opt);
    if (!r.ps) r.ps_opt = {};
    uint64_t k = Hash64(&r.vs_opt, sizeof(r.vs_opt), r.vs);
    k = Hash64(&r.ps_opt, sizeof(r.ps_opt), k ^ r.ps);
    k = Hash64(&r.state, sizeof(r.state), k);
    if (!recorded_.insert(k).second) return;
    if (recipes_file_.is_open()) Write(r);
    recipes_.push_back(std::move(r));
}

void Recipes::Write(const Recipe& r) {
    WriteMicrocode(r.vs);
    if (r.ps) WriteMicrocode(r.ps);
    microcode_file_.flush();
    recipes_file_.write(reinterpret_cast<const char*>(&r.vs), 8);
    recipes_file_.write(reinterpret_cast<const char*>(&r.ps), 8);
    recipes_file_.write(reinterpret_cast<const char*>(&r.vs_opt), sizeof(r.vs_opt));
    recipes_file_.write(reinterpret_cast<const char*>(&r.ps_opt), sizeof(r.ps_opt));
    recipes_file_.write(reinterpret_cast<const char*>(&r.state), sizeof(r.state));
    recipes_file_.flush();
}

// old per-renderer files converted; false drops a recipe
void Recipes::ReadOld(const wchar_t* suffix, uint32_t state_bytes,
                      const std::function<bool(const char* old, RecipeState& state)>& convert) {
    std::filesystem::path microcode_path = CacheFile(L"microcode", suffix);
    std::filesystem::path recipes_path = CacheFile(L"recipes", suffix);
    std::vector<char> file = ReadAll(microcode_path);
    size_t at = 4;
    if (file.size() >= at && U32(file.data()) == kMicrocodeMagic) {
        while (file.size() - at >= sizeof(MicrocodeRecord)) {
            MicrocodeRecord r;
            std::memcpy(&r, &file[at], sizeof(r));
            size_t bytes = size_t(r.dwords) * 4;
            if (file.size() - at - sizeof(r) < bytes || r.stage > 1) break;
            Microcode& m = microcode_[r.hash];
            m.stage = ShaderStage(r.stage);
            m.code.resize(r.dwords);
            std::memcpy(m.code.data(), &file[at + sizeof(r)], bytes);
            at += sizeof(r) + bytes;
        }
    }
    file = ReadAll(recipes_path);
    const size_t opt = sizeof(ShaderOptions);
    size_t taken = 0;
    auto take = [&](uint64_t vs, uint64_t ps, const char* vs_opt, const char* ps_opt, const char* old) {
        if (!microcode_.count(vs) || (ps && !microcode_.count(ps))) return;
        Recipe r;
        r.vs = vs;
        r.ps = ps;
        std::memcpy(&r.vs_opt, vs_opt, opt);
        std::memcpy(&r.ps_opt, ps_opt, opt);
        if (!convert(old, r.state)) return;
        Add(std::move(r));
        taken++;
    };
    if (file.size() >= 12 && U32(file.data()) == kOldRecipeMagic && U32(&file[4]) == state_bytes &&
        U32(&file[8]) == opt) {
        size_t size = 16 + 2 * opt + state_bytes;
        for (at = 12; file.size() - at >= size; at += size) {
            uint64_t vs, ps;
            std::memcpy(&vs, &file[at], 8);
            std::memcpy(&ps, &file[at + 8], 8);
            const char* p = &file[at + 16];
            take(vs, ps, p, p + opt, p + 2 * opt);
        }
    } else if (file.size() >= 8 && U32(file.data()) == kFirstRecipeMagic && state_bytes == sizeof(OldD3D12Key) &&
               U32(&file[4]) == sizeof(OldD3D12Key) + 16 + 2 * opt) {
        size_t size = sizeof(OldD3D12Key) + 16 + 2 * opt;
        for (at = 8; file.size() - at >= size; at += size) {
            uint64_t vs, ps;
            std::memcpy(&vs, &file[at + sizeof(OldD3D12Key)], 8);
            std::memcpy(&ps, &file[at + sizeof(OldD3D12Key) + 8], 8);
            const char* p = &file[at + sizeof(OldD3D12Key) + 16];
            take(vs, ps, p, p + opt, &file[at]);
        }
    }
    std::error_code ec;
    if (std::filesystem::exists(recipes_path, ec)) {
        LOGR("recipes: %zu from %ls converted to the shared store", taken, recipes_path.filename().c_str());
        std::filesystem::remove(recipes_path, ec);
        std::filesystem::remove(microcode_path, ec);
    }
}

// the executable's recipes, with the microcode of the title's files
void Recipes::ReadEmbedded() {
    {
        std::lock_guard lock(g_sources_lock);
        for (const Source& s : g_sources) {
            uint64_t hash = Hash64(s.code.data(), s.code.size() * 4);
            microcode_.try_emplace(hash, Microcode{s.stage, s.code});
            written_.insert(hash);
        }
    }
    const Embedded& own = EmbeddedCache();
    for (size_t i = 0; i < own.recipe_count; i++) {
        const EmbeddedRecipe& e = own.recipes[i];
        if (!microcode_.count(e.vs) || (e.ps && !microcode_.count(e.ps))) continue;
        Recipe r;
        r.vs = e.vs;
        r.ps = e.ps;
        r.ps_opt.alpha_test = e.alpha_test;
        r.ps_opt.vpos_reg = e.vpos_reg;
        r.state = own.states[e.state];
        Add(std::move(r));
    }
}

void Recipes::ReadFiles() {
    std::vector<char> file = ReadAll(StoreFile(L"microcode"));
    size_t at = 4;
    if (file.size() >= at && U32(file.data()) == kMicrocodeMagic) {
        while (file.size() - at >= sizeof(MicrocodeRecord)) {
            MicrocodeRecord r;
            std::memcpy(&r, &file[at], sizeof(r));
            size_t bytes = size_t(r.dwords) * 4;
            if (file.size() - at - sizeof(r) < bytes || r.stage > 1) break;
            Microcode& m = microcode_[r.hash];
            m.stage = ShaderStage(r.stage);
            m.code.resize(r.dwords);
            std::memcpy(m.code.data(), &file[at + sizeof(r)], bytes);
            at += sizeof(r) + bytes;
        }
    }
    file = ReadAll(StoreFile(L"recipes"));
    const size_t opt = sizeof(ShaderOptions);
    if (file.size() >= 12 && U32(file.data()) == kRecipeMagic && U32(&file[4]) == sizeof(RecipeState) &&
        U32(&file[8]) == opt) {
        size_t size = 16 + 2 * opt + sizeof(RecipeState);
        for (at = 12; file.size() - at >= size; at += size) {
            Recipe r;
            std::memcpy(&r.vs, &file[at], 8);
            std::memcpy(&r.ps, &file[at + 8], 8);
            std::memcpy(&r.vs_opt, &file[at + 16], opt);
            std::memcpy(&r.ps_opt, &file[at + 16 + opt], opt);
            std::memcpy(&r.state, &file[at + 16 + 2 * opt], sizeof(RecipeState));
            if (!microcode_.count(r.vs) || (r.ps && !microcode_.count(r.ps))) continue;
            Add(std::move(r));
        }
    }
    ReadOld(L"", sizeof(OldD3D12Key), [](const char* old, RecipeState& s) {
        OldD3D12Key k;
        std::memcpy(&k, old, sizeof(k));
        std::copy(std::begin(k.blend), std::end(k.blend), s.blend);
        s.color_mask = k.color_mask;
        s.color_control = k.color_control;
        s.depth_control = k.depth_control;
        s.stencil = k.stencil;
        s.su_mode = k.su_mode;
        s.poly_offset[0] = k.poly_offset[0];
        s.poly_offset[1] = k.poly_offset[1];
        std::copy(std::begin(k.rt_formats), std::end(k.rt_formats), s.colors);
        s.depth = k.ds_format != 0;
        s.samples = k.samples;
        s.topology = k.topology;
        s.strip_cut = k.strip_cut != 0;
        s.flags = kRecipePipeline;
        return true;
    });
    ReadOld(L"_vulkan", sizeof(OldVulkanKey), [](const char* old, RecipeState& s) {
        OldVulkanKey k;
        std::memcpy(&k, old, sizeof(k));
        std::copy(std::begin(k.blend), std::end(k.blend), s.blend);
        s.color_mask = k.color_mask;
        s.color_control = k.alpha_to_coverage ? 0x10 : 0;
        for (uint32_t i = 0; i < 4; i++) {
            s.colors[i] = FromVkFormat(k.colors[i]);
            if (k.colors[i] && !s.colors[i]) return false;
        }
        s.depth = k.depth != 0;
        s.samples = k.samples;
        s.topology = k.topology == 0 ? 1 : k.topology == 1 ? 2 : 3;
        s.flags = kRecipeVulkanOnly;
        return true;
    });
    ReadOld(L"_d3d11", 0, [](const char*, RecipeState& s) {
        s.flags = 0;
        return true;
    });
}

std::vector<Recipes::Recipe> Recipes::Load(ShaderTarget target) {
    std::lock_guard lock(lock_);
    if (!read_) {
        read_ = true;
        ReadEmbedded();
        size_t embedded = recipes_.size();
        ReadFiles();
        microcode_file_.open(StoreFile(L"microcode"), std::ios::binary | std::ios::trunc);
        microcode_file_.write(reinterpret_cast<const char*>(&kMicrocodeMagic), 4);
        recipes_file_.open(StoreFile(L"recipes"), std::ios::binary | std::ios::trunc);
        const uint32_t header[3] = {kRecipeMagic, uint32_t(sizeof(RecipeState)), uint32_t(sizeof(ShaderOptions))};
        recipes_file_.write(reinterpret_cast<const char*>(header), sizeof(header));
        for (size_t i = embedded; i < recipes_.size(); i++) Write(recipes_[i]);
    }
    std::vector<Recipe> out = recipes_;
    for (Recipe& r : out) {
        AdaptOptions(r.vs_opt, target);
        if (r.ps) AdaptOptions(r.ps_opt, target);
    }
    return out;
}

std::vector<Recipes::Built> Recipes::Build(const std::vector<Recipe>& recipes, ShaderTarget target, const Runner& run,
                                           std::vector<std::pair<size_t, size_t>>& uses, size_t& compiled) {
    const wchar_t* vs_profile = target == ShaderTarget::Dxbc ? L"vs_5_0" : L"vs_6_0";
    const wchar_t* ps_profile = target == ShaderTarget::Dxbc ? L"ps_5_0" : L"ps_6_0";
    std::vector<Built> built;
    std::unordered_map<uint64_t, size_t> at;
    std::unordered_map<uint64_t, Microcode> code;
    {
        std::lock_guard lock(lock_);
        auto variant = [&](uint64_t hash, const ShaderOptions& opt) {
            auto [it, added] = at.emplace(Hash64(&opt, sizeof(opt), hash), built.size());
            if (added) {
                const Microcode& m = microcode_.at(hash);
                code.try_emplace(hash, m);
                built.push_back({hash, m.stage, &opt, {}, {}});
            }
            return it->second;
        };
        uses.assign(recipes.size(), {SIZE_MAX, SIZE_MAX});
        for (size_t i = 0; i < recipes.size(); i++) {
            uses[i].first = variant(recipes[i].vs, recipes[i].vs_opt);
            if (recipes[i].ps) uses[i].second = variant(recipes[i].ps, recipes[i].ps_opt);
        }
    }
    std::atomic<size_t> made = 0;
    run(built.size(), [&](size_t i) {
        Built& b = built[i];
        const Microcode& m = code.at(b.hash);
        ShaderInfo info;
        std::string hlsl = TranslateShader(m.stage, m.code.data(), m.code.size(), *b.opt, info, target);
        const wchar_t* profile = m.stage == ShaderStage::Vertex ? vs_profile : ps_profile;
        b.key = KeyHlsl(hlsl, profile);
        if (FindDxil(b.key, b.code, target)) return;
        made++;
        if (!CompileHlsl(hlsl, profile, b.code, target)) b.code.clear();
    });
    compiled = made;
    return built;
}

void Recipes::Record(const Shader* vs, const ShaderOptions& vs_opt, const Shader* ps, const ShaderOptions* ps_opt,
                     const RecipeState& state) {
    Recipe r;
    r.vs = vs->hash;
    r.vs_opt = vs_opt;
    r.ps = ps ? ps->hash : 0;
    if (ps_opt) r.ps_opt = *ps_opt;
    r.state = state;
    std::lock_guard lock(lock_);
    if (!read_) return;
    microcode_.try_emplace(vs->hash, Microcode{vs->stage, vs->code});
    if (ps) microcode_.try_emplace(ps->hash, Microcode{ps->stage, ps->code});
    Add(std::move(r));
}

namespace {

struct Renderer {
    const char* name;
    ShaderTarget target;
    const wchar_t* vs_profile;
    const wchar_t* ps_profile;
    bool sampler_heap;
};
constexpr Renderer kRenderers[] = {
    {"D3D12", ShaderTarget::Dxil, L"vs_6_0", L"ps_6_0", true},
    {"Vulkan", ShaderTarget::Spirv, L"vs_6_0", L"ps_6_0", false},
    {"D3D11", ShaderTarget::Dxbc, L"vs_5_0", L"ps_5_0", false},
};

ShaderOptions OptionsFor(const Renderer& r, const Source& s) {
    ShaderOptions o;
    o.sampler_heap = r.sampler_heap;
    if (s.stage == ShaderStage::Pixel) o.vpos_reg = s.vpos_reg;
    return o;
}

struct Precompiler {
    const Renderer* renderer;
    std::atomic<size_t> pending = 0;
    std::atomic<size_t> compiled = 0;
    std::atomic<size_t> failed = 0;
    std::chrono::steady_clock::time_point start;
};
std::vector<std::shared_ptr<Precompiler>> g_precompilers;

void QueueSource(const std::shared_ptr<Precompiler>& p, const Source& s) {
    if (p->pending.fetch_add(1) == 0) p->start = std::chrono::steady_clock::now();
    PostIdle([p, &s] {
        const Renderer& r = *p->renderer;
        ShaderInfo info;
        std::string hlsl = TranslateShader(s.stage, s.code.data(), s.code.size(), OptionsFor(r, s), info, r.target);
        const wchar_t* profile = s.stage == ShaderStage::Vertex ? r.vs_profile : r.ps_profile;
        std::vector<uint8_t> code;
        if (!FindHlsl(hlsl, profile, code, r.target)) {
            if (CompileHlsl(hlsl, profile, code, r.target)) p->compiled++;
            else p->failed++;
        }
        if (p->pending.fetch_sub(1) == 1) {
            auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - p->start);
            std::lock_guard lock(g_sources_lock);
            LOGR("%s: %zu title shaders ready ahead of their draws, %zu compiled, %zu failed, in %lld ms", r.name,
                 g_sources.size(), p->compiled.load(), p->failed.load(), static_cast<long long>(took.count()));
        }
    });
}

std::filesystem::path PreparedFile() { return CacheDir() / "shaders_prepared.txt"; }
uint64_t SourcesKey() {
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::error_code ec;
    uint64_t key = std::filesystem::file_size(exe, ec);
    auto written = std::filesystem::last_write_time(exe, ec).time_since_epoch().count();
    key = Hash64(&written, sizeof(written), key);
    std::lock_guard lock(g_sources_lock);
    for (const Source& s : g_sources) key = Hash64(s.code.data(), s.code.size() * 4, key + uint8_t(s.vpos_reg));
    return key;
}

}  // namespace

void AddShaderSource(ShaderStage stage, const uint32_t* code, size_t dwords, int8_t vpos_reg) {
    if (!code || !dwords) return;
    uint64_t key = Hash64(code, dwords * 4, uint64_t(stage) * 256 + uint8_t(vpos_reg));
    std::lock_guard lock(g_sources_lock);
    if (!g_source_keys.insert(key).second) return;
    const Source& s = g_sources.emplace_back(Source{stage, {code, code + dwords}, vpos_reg});
    for (const std::shared_ptr<Precompiler>& p : g_precompilers) QueueSource(p, s);
}

void PrecompileSources(ShaderTarget target) {
    const Renderer* r = nullptr;
    for (const Renderer& each : kRenderers) {
        if (each.target == target) r = &each;
    }
    if (!r) return;
    std::lock_guard lock(g_sources_lock);
    for (const std::shared_ptr<Precompiler>& p : g_precompilers) {
        if (p->renderer == r) return;
    }
    auto p = std::make_shared<Precompiler>();
    p->renderer = r;
    g_precompilers.push_back(p);
    for (const Source& s : g_sources) QueueSource(p, s);
}

std::vector<SourceBuild> SourceBuilds(unsigned threads, bool missing) {
    std::vector<const Source*> sources;
    {
        std::lock_guard lock(g_sources_lock);
        for (const Source& s : g_sources) sources.push_back(&s);
    }
    size_t count = sources.size() * std::size(kRenderers);
    std::vector<SourceBuild> builds(count);
    std::vector<uint8_t> wanted(count, 1);
    std::atomic<size_t> next = 0;
    auto work = [&] {
        for (size_t i; (i = next++) < count;) {
            const Renderer& r = kRenderers[i / sources.size()];
            const Source& s = *sources[i % sources.size()];
            ShaderInfo info;
            SourceBuild& b = builds[i];
            b.renderer = r.name;
            b.target = r.target;
            b.profile = s.stage == ShaderStage::Vertex ? r.vs_profile : r.ps_profile;
            b.hlsl = TranslateShader(s.stage, s.code.data(), s.code.size(), OptionsFor(r, s), info, r.target);
            std::vector<uint8_t> code;
            if (missing) wanted[i] = !FindHlsl(b.hlsl, b.profile, code, r.target);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < std::max(threads, 1u); t++) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
    std::vector<SourceBuild> out;
    for (size_t i = 0; i < count; i++) {
        if (wanted[i]) out.push_back(std::move(builds[i]));
    }
    return out;
}

bool RunSourceBuild(const SourceBuild& b) {
    std::vector<uint8_t> code;
    return CompileHlsl(b.hlsl, b.profile, code, b.target);
}

bool SourcesPrepared() {
    std::ifstream f(PreparedFile());
    uint64_t key = 0;
    if (!(f >> std::hex >> key) || key != SourcesKey()) return false;
    for (const Renderer& r : kRenderers) {
        uint64_t bytes = 0;
        if (!(f >> std::dec >> bytes) || ShaderCacheBytes(r.target) < bytes) return false;
    }
    return true;
}

void MarkSourcesPrepared() {
    std::ofstream f(PreparedFile(), std::ios::trunc);
    f << std::hex << SourcesKey() << "\n";
    for (const Renderer& r : kRenderers) f << std::dec << ShaderCacheBytes(r.target) << "\n";
}

}  // namespace gpu
