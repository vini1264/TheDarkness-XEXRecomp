// xex_shaders: a title's shaders, translated and compiled for the three renderers into shader_cache.cpp
#include <toml++/toml.hpp>

#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "gpu/compiler.h"
#include "gpu/embedded.h"
#include "gpu/recipes.h"
#include "xdk/shader_files.h"
#include "xex/xex.h"

namespace fs = std::filesystem;

namespace {

fs::path g_folder;  // the compiled shaders of earlier runs are in its cache folder
std::vector<gpu::RecipeState> g_states;
std::vector<gpu::EmbeddedRecipe> g_recipes;
gpu::Embedded g_embedded;

}  // namespace

// what the runtime's files ask of the executable
std::filesystem::path app::ExeDir() { return g_folder; }
const gpu::Embedded& gpu::EmbeddedCache() { return g_embedded; }
void logx::Write(Level lv, const char* fmt, ...) {
    if (lv != Level::Error) return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
}

namespace {

using gpu::ShaderTarget;

constexpr size_t kStateWords = sizeof(gpu::RecipeState) / 4;
constexpr const char* kTargetNames[] = {"Direct3D 12", "Direct3D 11", "Vulkan"};

std::vector<uint8_t> ReadFile(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

// only on change, so nothing is compiled again
bool WriteFile(const fs::path& path, const std::string& text) {
    std::vector<uint8_t> old = ReadFile(path);
    if (old.size() == text.size() && !std::memcmp(old.data(), text.data(), text.size())) return true;
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(text.data(), std::streamsize(text.size()));
    return bool(f);
}

unsigned Threads() {
    constexpr uint64_t kBuildBytes = 256ull << 20;  // DXC's peak, with room
    MEMORYSTATUSEX m{sizeof(m)};
    uint64_t by_memory = GlobalMemoryStatusEx(&m) ? m.ullAvailPhys / kBuildBytes : 1;
    return unsigned(std::clamp<uint64_t>(by_memory, 1, std::max(std::thread::hardware_concurrency(), 1u)));
}

void Run(size_t count, const std::function<void(size_t)>& job) {
    std::atomic<size_t> next = 0;
    std::vector<std::thread> threads;
    for (unsigned t = Threads(); t; t--) {
        threads.emplace_back([&] {
            for (size_t i; (i = next++) < count;) job(i);
        });
    }
    for (std::thread& t : threads) t.join();
}

// Recipes as text: "state" lines, then the states each pair of shaders draws with

void ReadRecipes(const fs::path& path) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::string word;
        if (!(in >> word) || word[0] == '#') continue;
        if (word == "state") {
            uint32_t words[kStateWords] = {};
            for (uint32_t& w : words) in >> std::hex >> w;
            std::memcpy(&g_states.emplace_back(), words, sizeof(words));
            continue;
        }
        uint64_t vs = std::strtoull(word.c_str(), nullptr, 16);
        in >> word;
        uint64_t ps = std::strtoull(word.c_str(), nullptr, 16);
        while (in >> word) {
            char* at = nullptr;
            gpu::EmbeddedRecipe r{vs, ps, uint32_t(std::strtoul(word.c_str(), &at, 10)), -1, false};
            if (*at == 'a') r.alpha_test = true, at++;
            if (*at == 'v') r.vpos_reg = int8_t(std::strtol(at + 1, nullptr, 10));
            if (r.state < g_states.size()) g_recipes.push_back(r);
        }
    }
    g_embedded.states = g_states.data();
    g_embedded.recipes = g_recipes.data();
    g_embedded.recipe_count = g_recipes.size();
}

bool OnlyKnownOptions(const gpu::Recipes::Recipe& r) {
    gpu::ShaderOptions ps;
    ps.alpha_test = r.ps_opt.alpha_test;
    ps.vpos_reg = r.ps_opt.vpos_reg;
    const gpu::ShaderOptions vs;
    return !std::memcmp(&vs, &r.vs_opt, sizeof(vs)) && !std::memcmp(&ps, &r.ps_opt, sizeof(ps));
}

std::string RecipeText(const std::vector<gpu::Recipes::Recipe>& recipes) {
    std::vector<gpu::RecipeState> states = g_states;  // kept in order: small changes to the file
    std::map<std::pair<uint64_t, uint64_t>, std::string> pairs;
    size_t left_out = 0;
    for (const gpu::Recipes::Recipe& r : recipes) {
        if (!OnlyKnownOptions(r)) {
            left_out++;
            continue;
        }
        auto same = [&](const gpu::RecipeState& s) { return !std::memcmp(&s, &r.state, sizeof(s)); };
        size_t state = size_t(std::find_if(states.begin(), states.end(), same) - states.begin());
        if (state == states.size()) states.push_back(r.state);
        std::string& uses = pairs[{r.vs, r.ps}];
        uses += " " + std::to_string(state);
        if (r.ps_opt.alpha_test) uses += "a";
        if (r.ps_opt.vpos_reg >= 0) uses += "v" + std::to_string(r.ps_opt.vpos_reg);
    }
    if (left_out) std::printf("%zu recipes left out: options the text has no letter for\n", left_out);
    std::string text = "# The pipelines the game draws with, made before its first frame. Recorded while playing:\n"
                       "# out\\build\\release\\xex_shaders.exe --record adds the new ones\n"
                       "# state: RecipeState's words; below, vertex shader, pixel shader, states (a = alpha test)\n";
    char b[64];
    for (const gpu::RecipeState& s : states) {
        uint32_t words[kStateWords];
        std::memcpy(words, &s, sizeof(words));
        text += "state";
        for (uint32_t w : words) std::snprintf(b, sizeof(b), " %x", w), text += b;
        text += "\n";
    }
    for (const auto& [pair, uses] : pairs) {
        std::snprintf(b, sizeof(b), "%016llx %016llx", static_cast<unsigned long long>(pair.first),
                      static_cast<unsigned long long>(pair.second));
        text += b + uses + "\n";
    }
    return text;
}

using Compiled = std::map<uint64_t, std::pair<gpu::HlslKey, std::vector<uint8_t>>>;

std::vector<uint8_t> Records(const Compiled& shaders) {
    std::vector<uint8_t> out;
    for (const auto& [key, shader] : shaders) {
        const std::vector<uint8_t>& code = shader.second;
        const uint32_t sum = uint32_t(gpu::Hash64(code.data(), code.size()));
        const gpu::ShaderRecord r{key, shader.first.check, uint32_t(code.size()), sum};
        const auto* p = reinterpret_cast<const uint8_t*>(&r);
        out.insert(out.end(), p, p + sizeof(r));
        out.insert(out.end(), code.begin(), code.end());
    }
    return out;
}

void AddArray(std::string& cpp, const std::string& name, std::vector<uint8_t> bytes) {
    bytes.resize((bytes.size() + 7) / 8 * 8);
    cpp += "constexpr uint64_t " + name + "[] = {";
    char b[32];
    for (size_t i = 0; i < bytes.size(); i += 8) {
        uint64_t v;
        std::memcpy(&v, &bytes[i], 8);
        std::snprintf(b, sizeof(b), "%s0x%llx,", i % 48 ? "" : "\n", static_cast<unsigned long long>(v));
        cpp += b;
    }
    cpp += "\n};\n";
}

std::string RecipeTables() {
    std::string cpp = "constexpr RecipeState kStates[] = {\n";
    char b[256];
    for (const gpu::RecipeState& s : g_states) {
        std::snprintf(b, sizeof(b), "    {{%u,%u,%u,%u},%u,%u,%u,%u,%u,{%af,%af},{%u,%u,%u,%u},%u,%u,%u,%u,%u},\n",
                      s.blend[0], s.blend[1], s.blend[2], s.blend[3], s.color_mask, s.color_control, s.depth_control,
                      s.stencil, s.su_mode, s.poly_offset[0], s.poly_offset[1], s.colors[0], s.colors[1], s.colors[2],
                      s.colors[3], s.depth, s.samples, s.topology, s.strip_cut, s.flags);
        cpp += b;
    }
    cpp += "};\nconstexpr EmbeddedRecipe kRecipes[] = {\n";
    for (const gpu::EmbeddedRecipe& r : g_recipes) {
        std::snprintf(b, sizeof(b), "    {0x%llx,0x%llx,%u,%d,%s},\n", static_cast<unsigned long long>(r.vs),
                      static_cast<unsigned long long>(r.ps), r.state, r.vpos_reg, r.alpha_test ? "true" : "false");
        cpp += b;
    }
    return cpp + "};\n";
}

// the shaders in the title's archives, then those in its executable
void AddSources(const toml::table& config, const fs::path& assets, const fs::path& xex) {
    size_t found = 0;
    auto add = [&](gpu::ShaderStage stage, const std::vector<uint32_t>& code, int8_t vpos) {
        gpu::AddShaderSource(stage, code.data(), code.size(), vpos);
        found++;
    };
    if (auto files = config["xex"]["shader_files"].as_array()) {
        for (const toml::node& n : *files) {
            std::string name = n.value_or(std::string());
            std::vector<uint8_t> file = ReadFile(assets / name);
            found = 0;
            d3d::ForEachShaderContainer(file, add);
            std::printf("%zu shaders in %s%s\n", found, name.c_str(), file.empty() ? ", which was not found" : "");
        }
    }
    xex::Image image;
    std::string error;
    if (!image.Load(ReadFile(xex), error)) {
        std::printf("%s: %s\n", xex.filename().string().c_str(), error.c_str());
        return;
    }
    found = 0;
    d3d::ForEachShaderContainer(image.memory, add);
    std::printf("%zu shaders in %s\n", found, xex.filename().string().c_str());
}

int Build(const fs::path& out) {
    std::vector<gpu::SourceBuild> missing;
    std::vector<gpu::SourceBuild> all;
    for (size_t t = 0; t < gpu::kShaderTargets; t++) {
        for (gpu::SourceBuild& b : gpu::SourceBuilds(ShaderTarget(t), Threads(), true)) missing.push_back(std::move(b));
        for (gpu::SourceBuild& b : gpu::SourceBuilds(ShaderTarget(t), Threads(), false)) all.push_back(std::move(b));
    }
    std::printf("%zu shader builds for the three renderers\n", missing.size());
    std::fflush(stdout);
    std::atomic<size_t> done = 0;
    std::atomic<size_t> failed = 0;
    Run(missing.size(), [&](size_t i) {
        if (!gpu::RunSourceBuild(missing[i])) failed++;
        size_t n = ++done;
        if (n * 10 / missing.size() == (n - 1) * 10 / missing.size()) return;
        std::printf("  %zu%%\n", n * 100 / missing.size());
        std::fflush(stdout);
    });

    Compiled compiled[gpu::kShaderTargets];
    for (const gpu::SourceBuild& b : all) {
        gpu::HlslKey key = gpu::KeyHlsl(b.hlsl, b.profile);
        std::vector<uint8_t> code;
        if (gpu::FindDxil(key, code, b.target)) compiled[size_t(b.target)][key.key] = {key, std::move(code)};
    }
    for (size_t t = 0; t < gpu::kShaderTargets; t++) {
        gpu::Recipes::Set set = gpu::Recipes::Shared().Build(ShaderTarget(t), Run);
        for (gpu::Recipes::Built& b : set.built) {
            if (b.code.empty()) failed++;
            else compiled[t][b.key.key] = {b.key, std::move(b.code)};
        }
    }
    if (failed) std::printf("%zu shaders did not compile, the game tries again when it draws\n", failed.load());

    std::string cpp = "// Written by xex_shaders from the player's own game files: do not edit or publish\n"
                      "#include \"gpu/embedded.h\"\n\nnamespace gpu {\nnamespace {\n\n";
    std::string table;
    for (size_t t = 0; t < gpu::kShaderTargets; t++) {
        std::vector<uint8_t> records = Records(compiled[t]);
        if (records.empty()) {
            table += "    {},\n";
            continue;
        }
        std::vector<uint8_t> packed = gpu::Pack(records);
        std::vector<uint8_t> back;
        if (!gpu::Unpack(packed.data(), packed.size(), back, records.size()) || back != records) {
            std::printf("the packed shaders do not read back\n");
            return 1;
        }
        std::printf("%s: %zu shaders, %.1f MB, packed %.1f MB\n", kTargetNames[t], compiled[t].size(),
                    double(records.size()) / 1048576, double(packed.size()) / 1048576);
        std::string name = "kShaders" + std::to_string(t);
        AddArray(cpp, name, packed);
        table += "    {" + name + ", " + std::to_string(packed.size()) + ", " + std::to_string(records.size()) + "},\n";
    }
    if (!g_recipes.empty()) cpp += RecipeTables();
    cpp += "\nconstexpr Embedded kEmbedded = {{\n" + table + "}";
    if (!g_recipes.empty()) cpp += ", kStates, kRecipes, " + std::to_string(g_recipes.size());
    cpp += "};\n\n}  // namespace\n\nconst Embedded& EmbeddedCache() { return kEmbedded; }\n\n}  // namespace gpu\n";
    if (WriteFile(out, cpp)) return 0;
    std::printf("%s cannot be written\n", out.string().c_str());
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> options;
    bool record = false;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--record") record = true;
        else if (arg.starts_with("--") && i + 1 < argc) options[arg.substr(2)] = argv[++i];
    }
    if (record) {
        options.try_emplace("config", "config/game.toml");
        options.try_emplace("assets", "assets");
        options.try_emplace("xex", "assets/default.xex");
        options.try_emplace("pipelines", "config/pipelines.txt");
        options.try_emplace("folder", fs::absolute(argv[0]).parent_path().string());
    }
    for (const char* name : {"config", "assets", "xex", "pipelines", "folder"}) {
        if (options.contains(name)) continue;
        std::printf("usage: xex_shaders --config <toml> --assets <folder> --xex <file> --pipelines <txt> "
                    "--folder <for its cache> --out <cpp>\n       xex_shaders --record, from the project's folder\n");
        return 1;
    }
    try {
        toml::table config = toml::parse_file(options["config"]);
        g_folder = fs::absolute(options["folder"]);
        gpu::g_gamma_textures = config["xex"]["gamma_textures"].value_or(true);
        gpu::g_title_depth = config["xex"]["title_depth"].value_or(false);
        ReadRecipes(options["pipelines"]);
        AddSources(config, options["assets"], options["xex"]);
        if (!record) return Build(options["out"]);
        std::vector<gpu::Recipes::Recipe> recipes = gpu::Recipes::Shared().Load(ShaderTarget::Dxbc);
        std::printf("%zu recipes, %zu before\n", recipes.size(), g_recipes.size());
        return WriteFile(options["pipelines"], RecipeText(recipes)) ? 0 : 1;
    } catch (const toml::parse_error& e) {
        std::printf("%s: %s\n", options["config"].c_str(), std::string(e.description()).c_str());
        return 1;
    }
}
