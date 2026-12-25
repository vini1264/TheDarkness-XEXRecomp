#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

#include <dxgiformat.h>

#include "gpu/xenos_format.h"

// Texture packs and dumps, keyed by a hash of level 0
namespace gpu::texturedumper {

struct Level {
    std::vector<uint8_t> px;
    uint32_t pitch = 0;
};

struct Image {
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<Level> levels;
};

enum class Lookup { None, Loading, Ready };

bool Update();
uint32_t Generation();
bool Replacing();

bool Covers(const xenos::TextureFetch& t, DXGI_FORMAT host);
// never 0
uint64_t Key(const xenos::TextureFetch& t, const Level& top);
bool WantsDump(uint64_t key);
// PNG level 0, or DDS with every level
void Dump(uint64_t key, Image img);
// PNG where dumps write one, else DDS
void Save(const std::filesystem::path& stem, Image img);

Lookup Take(uint64_t key, Image& out);

}  // namespace gpu::texturedumper
