// The game in assets; its xex must match the recompiled one
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cwctype>
#include <fstream>
#include <string_view>

#include "app/app.h"
#include "core/log.h"
#include "image_symbols.h"
#include "kernel/crypto.h"
#include "kernel/disc.h"
#include "xex/package.h"

extern const char kImageSha1[];

namespace app {

namespace {

namespace fs = std::filesystem;

// assets beside the exe or up to five folders above
fs::path FindFolder(const char* name) {
    auto dir = ExeDir();
    std::error_code ec;
    for (int i = 0; i < 6; i++) {
        if (fs::is_directory(dir / name, ec)) return dir / name;
        if (!dir.has_parent_path() || dir.parent_path() == dir) break;
        dir = dir.parent_path();
    }
    return {};
}

bool ReadHostFile(const fs::path& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

// optional title update package
void AddUpdate(const fs::path& assets, GameFiles& game) {
    if (!*IMAGE_UPDATES) return;
    for (const fs::path& path : xex::PackagesIn(assets)) {
        xex::PackageInfo info;
        if (!xex::ReadPackageInfo(path, info) || info.content_type != xex::kInstallerContent) continue;
        std::vector<uint8_t> file;
        if (!ReadHostFile(path, file)) continue;
        std::string sha = Sha1(file);
        bool supported = std::string_view(IMAGE_UPDATES).find(sha) != std::string_view::npos;
        LOGR("Game: package %s, sha1 %s%s", path.filename().string().c_str(), sha.c_str(),
             supported ? ", the title update" : ", not a title update this build knows");
        if (!supported) continue;
        game.update = std::move(file);
        return;
    }
}

const Release* g_release = nullptr;  // FindGame's
std::vector<uint32_t> g_languages;   // FindLanguages'

// a release of this executable's xex with that SHA-1, null for none
const Release* ReleaseWith(const std::string& sha) {
    for (const Release& r : kGame.releases)
        if (std::string_view(r.xex) == IMAGE_XEX && sha == r.sha1) return &r;
    return nullptr;
}

}  // namespace

const Release* FoundRelease() { return g_release; }

void FindLanguages(const GameFiles& game) {
    const kernel::Disc* disc = kernel::MountedDisc();
    std::error_code ec;
    for (const GameLanguage& l : kGame.language_files)
        if (disc ? disc->Find(l.folder) != nullptr : fs::is_directory(game.dir / l.folder, ec)) g_languages.push_back(l.id);
}

const std::vector<uint32_t>& Languages() {
    if (g_release && !g_release->languages.empty()) return g_release->languages;
    return g_languages.empty() ? kGame.languages : g_languages;
}

std::vector<GameLanguage> LanguageFiles() {
    std::vector<GameLanguage> list;
    for (const GameLanguage& l : kGame.language_files)
        if (std::find(g_languages.begin(), g_languages.end(), l.id) != g_languages.end()) list.push_back(l);
    return list;
}

std::string Sha1(const std::vector<uint8_t>& data) {
    alignas(8) uint8_t ctx[128];
    uint8_t digest[20];
    crypto::ShaInit(ctx);
    crypto::ShaUpdate(ctx, data.data(), data.size());
    crypto::ShaFinal(ctx, digest);
    std::string hex;
    for (uint8_t b : digest) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

bool FindGame(GameFiles& game) {
    fs::path assets = FindFolder(IMAGE_ASSETS);
    std::vector<fs::path> images;
    std::error_code ec;
    if (!assets.empty())
        for (auto& e : fs::directory_iterator(assets, ec)) {
            std::wstring ext = e.path().extension().wstring();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](wchar_t c) { return wchar_t(std::towlower(c)); });
            if (ext == L".iso" && e.is_regular_file(ec)) images.push_back(e.path());
        }
    std::sort(images.begin(), images.end());
    for (const fs::path& package : xex::ArcadeGamesIn(assets)) images.push_back(package);

    // extracted files before images
    GameFiles other;
    std::unique_ptr<kernel::Disc> other_disc;
    fs::path other_name;
    auto consider = [&](const fs::path& name, std::vector<uint8_t> xex, std::unique_ptr<kernel::Disc> disc) {
        std::string sha = Sha1(xex);
        const Release* release = sha == kImageSha1 ? nullptr : ReleaseWith(sha);
        bool match = sha == kImageSha1 || release;
        const char* note = match ? "" : ", another release";
        LOGR("Game: %s in %s, sha1 %s%s", IMAGE_XEX, name.string().c_str(), sha.c_str(), note);
        if (match) {
            game = {assets, std::move(xex), {}, release ? release->config : nullptr};
            g_release = release;
            kernel::MountDisc(std::move(disc));
            return true;
        }
        if (other_name.empty()) {
            other = {assets, std::move(xex)};
            other_disc = std::move(disc);
            other_name = name;
        }
        return false;
    };

    const Release* release = nullptr;
    fs::path release_dir;
    std::vector<uint8_t> release_xex;
    for (const Release& r : kGame.releases) {
        if (!r.folder || std::string_view(r.xex) != IMAGE_XEX) continue;
        fs::path folder = FindFolder(r.folder);
        if (release || folder.empty()) continue;
        std::vector<fs::path> dirs = {folder};
        for (auto& e : fs::directory_iterator(folder, ec))
            if (e.is_directory(ec)) dirs.push_back(e.path());
        for (const fs::path& dir : dirs)
            if (!release && ReadHostFile(dir / r.xex, release_xex) && Sha1(release_xex) == r.sha1) {
                release = &r;
                release_dir = dir;
            }
    }
    auto start_release = [&] {
        const char* config = release->config ? release->config : "the game's config";
        LOGR("Game: %s in %s, the release %s builds", release->xex, release_dir.string().c_str(), config);
        game = {release_dir, std::move(release_xex), {}, release->config};
        g_release = release;
        return true;
    };

    std::vector<uint8_t> xex;
    bool extracted = !assets.empty() && ReadHostFile(assets / IMAGE_XEX, xex);
    if (release && ((extracted && Sha1(xex) == kImageSha1) || !images.empty())) {
        int pick = Choose(L"Which version do you want to start?", {kGame.short_title, release->name});
        if (pick < 0) return false;
        if (pick == 1) return start_release();
    }
    if (extracted && consider(assets, std::move(xex), nullptr)) {
        AddUpdate(assets, game);
        return true;
    }
    for (const fs::path& image : images) {
        auto disc = std::make_unique<kernel::Disc>();
        std::string error;
        if (!disc->Open(image, error)) {
            LOGR("game: %s: %s", image.string().c_str(), error.c_str());
            continue;
        }
        if (!disc->Load(IMAGE_XEX, xex)) {
            LOGR("game: %s has no %s", image.string().c_str(), IMAGE_XEX);
            continue;
        }
        if (!consider(image, std::move(xex), std::move(disc))) continue;
        AddUpdate(assets, game);
        return true;
    }

    if (release) return start_release();

    if (other_name.empty()) {
        MessageBoxW(nullptr, kGame.missing, kGame.short_title, MB_ICONERROR);
        return false;
    }
    std::wstring text = other_name.filename().wstring() +
                        L" is a different release of the game than this build was made from, and will most likely "
                        L"crash.\n\nStart it anyway?";
    if (MessageBoxW(nullptr, text.c_str(), kGame.short_title, MB_ICONWARNING | MB_YESNO | MB_DEFBUTTON2) != IDYES) return false;
    game = std::move(other);
    kernel::MountDisc(std::move(other_disc));
    return true;
}

}  // namespace app
