// Achievement pop-up; pictures go into ImGui's font atlas
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "imgui.h"
#include "xam/xam.h"

using Microsoft::WRL::ComPtr;

namespace app {

namespace {

constexpr float kFontPixels = 48;
constexpr float kFadeIn = 0.35f;
constexpr float kShown = 5.5f;
constexpr float kFadeOut = 0.6f;
constexpr float kReference = 1080;
constexpr float kHeight = 96;
constexpr float kWidth = 560;
constexpr float kMargin = 88;
constexpr float kPad = 14;
constexpr float kTitleSize = 24;
constexpr float kNameSize = 31;

struct Picture {
    ImVec2 uv0, uv1;
    int rect = -1;
    std::vector<uint8_t> rgba;
    UINT w = 0, h = 0;
};

struct Shown {
    std::string name;
    uint16_t gamerscore = 0;
    uint32_t image = 0;
    double start = -1;
};

bool g_prepared = false;
ImFont* g_font = nullptr;
std::map<uint32_t, Picture> g_pictures;
std::map<uint16_t, xam::Achievement> g_list;
std::deque<Shown> g_queue;

bool Decode(const std::vector<uint8_t>& png, Picture& p) {
    HRESULT init = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    bool ok = false;
    {
        ComPtr<IWICImagingFactory> wic;
        ComPtr<IWICStream> stream;
        ComPtr<IWICBitmapDecoder> decoder;
        ComPtr<IWICBitmapFrameDecode> frame;
        ComPtr<IWICFormatConverter> converter;
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic));
        if (SUCCEEDED(hr)) hr = wic->CreateStream(&stream);
        if (SUCCEEDED(hr)) hr = stream->InitializeFromMemory(const_cast<BYTE*>(png.data()), DWORD(png.size()));
        if (SUCCEEDED(hr)) hr = wic->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnLoad, &decoder);
        if (SUCCEEDED(hr)) hr = decoder->GetFrame(0, &frame);
        if (SUCCEEDED(hr)) hr = wic->CreateFormatConverter(&converter);
        if (SUCCEEDED(hr))
            hr = converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0,
                                       WICBitmapPaletteTypeCustom);
        if (SUCCEEDED(hr)) hr = converter->GetSize(&p.w, &p.h);
        if (SUCCEEDED(hr) && p.w && p.h && p.w <= 256 && p.h <= 256) {
            p.rgba.resize(size_t(p.w) * p.h * 4);
            hr = converter->CopyPixels(nullptr, p.w * 4, UINT(p.rgba.size()), p.rgba.data());
            ok = SUCCEEDED(hr);
        }
    }
    if (SUCCEEDED(init)) CoUninitialize();
    return ok;
}

}  // namespace

void PrepareUiAtlas() {
    if (g_prepared) return;
    g_prepared = true;
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    if (atlas->IsBuilt()) {
        LOGE("achievement pop-up: the UI atlas was built before its pictures were added");
        return;
    }
    if (atlas->Fonts.empty()) {
        ImFontConfig config;
        config.SizePixels = std::round(13 * std::max(1.0f, float(Output().height) / 720));  // sharp on large screens
        atlas->AddFontDefault(&config);
    }
    wchar_t windows[MAX_PATH];
    UINT n = GetWindowsDirectoryW(windows, MAX_PATH);
    std::filesystem::path ttf = std::filesystem::path(std::wstring(windows, n)) / L"Fonts" / L"segoeui.ttf";
    std::error_code ec;
    if (n && std::filesystem::exists(ttf, ec)) g_font = atlas->AddFontFromFileTTF(ttf.string().c_str(), kFontPixels);
    for (const xam::Achievement& a : xam::Achievements()) {
        g_list[a.id] = a;
        if (g_pictures.count(a.image)) continue;
        std::vector<uint8_t> png = xam::AchievementImage(a.image);
        Picture p;
        if (png.empty() || !Decode(png, p)) continue;
        p.rect = atlas->AddCustomRectRegular(int(p.w), int(p.h));
        g_pictures[a.image] = std::move(p);
    }
    unsigned char* pixels = nullptr;
    int tw = 0, th = 0;
    atlas->GetTexDataAsRGBA32(&pixels, &tw, &th);
    for (auto& [id, p] : g_pictures) {
        const ImFontAtlasCustomRect* r = atlas->GetCustomRectByIndex(p.rect);
        if (!r || !r->IsPacked() || !pixels) continue;
        for (UINT y = 0; y < p.h; y++)
            std::memcpy(pixels + (size_t(r->Y + y) * tw + r->X) * 4, p.rgba.data() + size_t(y) * p.w * 4, p.w * 4);
        atlas->CalcCustomRectUV(r, &p.uv0, &p.uv1);
        p.rgba = {};
    }
    LOGR("achievement pop-up: %zu pictures in a %dx%d UI atlas", g_pictures.size(), tw, th);
}

void DrawAchievementPopup() {
    std::vector<uint16_t> unlocked = xam::TakeUnlocked();
    if (!Get().achievement_popup) {
        g_queue.clear();
        return;
    }
    for (uint16_t id : unlocked) {
        auto it = g_list.find(id);
        if (it == g_list.end()) continue;
        g_queue.push_back({it->second.name, it->second.gamerscore, it->second.image});
    }
    if (g_queue.empty()) return;
    ImGuiIO& io = ImGui::GetIO();
    double now = ImGui::GetTime();
    Shown& s = g_queue.front();
    if (s.start < 0) s.start = now;
    float t = float(now - s.start);
    if (t > kFadeIn + kShown + kFadeOut) {
        g_queue.pop_front();
        return;
    }
    float alpha = t < kFadeIn ? t / kFadeIn : t > kFadeIn + kShown ? 1 - (t - kFadeIn - kShown) / kFadeOut : 1;
    float ease = 1 - (1 - alpha) * (1 - alpha);

    float k = io.DisplaySize.y / kReference;
    ImFont* font = g_font ? g_font : ImGui::GetFont();
    float title = kTitleSize * k, name_size = kNameSize * k;
    std::string line = std::to_string(s.gamerscore) + "G - " + s.name;
    float text_w = font->CalcTextSizeA(name_size, FLT_MAX, 0, line.c_str()).x;
    float h = kHeight * k, pad = kPad * k, pic = h - 2 * pad;
    float w = std::max(kWidth * k, pic + 3 * pad + text_w + h / 2);
    ImVec2 p0((io.DisplaySize.x - w) / 2, io.DisplaySize.y - kMargin * k - h + (1 - ease) * 24 * k);
    ImVec2 p1(p0.x + w, p0.y + h);

    auto colour = [&](uint32_t rgb, float a) { return ImGui::GetColorU32(ImVec4(
        float((rgb >> 16) & 255) / 255, float((rgb >> 8) & 255) / 255, float(rgb & 255) / 255, a * alpha)); };
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    dl->AddRectFilled(p0, p1, colour(0x141414, 0.92f), h / 2);
    dl->AddRect(p0, p1, colour(0x6A6A6A, 0.8f), h / 2, 0, std::max(1.0f, 2 * k));

    ImVec2 c0(p0.x + pad + h / 6, p0.y + pad);
    auto it = g_pictures.find(s.image);
    if (it != g_pictures.end() && it->second.rect >= 0)
        dl->AddImageRounded(io.Fonts->TexID, c0, ImVec2(c0.x + pic, c0.y + pic), it->second.uv0, it->second.uv1,
                            colour(0xFFFFFF, 1), 6 * k);
    float x = c0.x + pic + 1.5f * pad;
    float y = p0.y + (h - title - name_size * 1.15f) / 2;
    dl->AddText(font, title, ImVec2(x, y), colour(0xB8B8B8, 1), "Achievement unlocked");
    dl->AddText(font, name_size, ImVec2(x, y + title * 1.1f), colour(0xFFFFFF, 1), line.c_str());
}

}  // namespace app
