// Screenshots: the frame without the UI, as PNG
#include "gpu/screenshot.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "app/app.h"
#include "core/log.h"

namespace gpu {

namespace {

using Microsoft::WRL::ComPtr;

// screenshots\<game>_<date>_<time>.png, _2 and on
std::filesystem::path NextPath() {
    std::filesystem::path dir = app::ExeDir() / L"screenshots";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_s(&local, &now);
    wchar_t stamp[32];
    std::wcsftime(stamp, std::size(stamp), L"%Y-%m-%d_%H-%M-%S", &local);
    std::wstring base = std::wstring(app::kGame.name) + L"_" + stamp;
    std::filesystem::path path = dir / (base + L".png");
    for (int n = 2; std::filesystem::exists(path, ec); n++) path = dir / (base + L"_" + std::to_wstring(n) + L".png");
    return path;
}

void WritePng(const std::filesystem::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& bgra) {
    HRESULT init = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    {
        ComPtr<IWICImagingFactory> wic;
        ComPtr<IWICStream> file;
        ComPtr<IWICBitmapEncoder> encoder;
        ComPtr<IWICBitmapFrameEncode> frame;
        WICPixelFormatGUID format = GUID_WICPixelFormat32bppBGRA;
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic));
        if (SUCCEEDED(hr)) hr = wic->CreateStream(&file);
        if (SUCCEEDED(hr)) hr = file->InitializeFromFilename(path.c_str(), GENERIC_WRITE);
        if (SUCCEEDED(hr)) hr = wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder);
        if (SUCCEEDED(hr)) hr = encoder->Initialize(file.Get(), WICBitmapEncoderNoCache);
        if (SUCCEEDED(hr)) hr = encoder->CreateNewFrame(&frame, nullptr);
        if (SUCCEEDED(hr)) hr = frame->Initialize(nullptr);
        if (SUCCEEDED(hr)) hr = frame->SetSize(w, h);
        if (SUCCEEDED(hr)) hr = frame->SetPixelFormat(&format);
        if (SUCCEEDED(hr)) hr = frame->WritePixels(h, w * 4, UINT(bgra.size()), const_cast<BYTE*>(bgra.data()));
        if (SUCCEEDED(hr)) hr = frame->Commit();
        if (SUCCEEDED(hr)) hr = encoder->Commit();
        if (SUCCEEDED(hr)) {
            LOGR("screenshot: %ls", path.c_str());
        } else {
            LOGE("screenshot: %ls not written (0x%08lx)", path.c_str(), static_cast<unsigned long>(hr));
        }
    }
    if (SUCCEEDED(init)) CoUninitialize();
}

}  // namespace

void SaveScreenshot(uint32_t w, uint32_t h, const uint8_t* bgra, size_t pitch, bool rgba16) {
    if (!w || !h || !bgra) return;
    std::vector<uint8_t> px(size_t(w) * h * 4);
    for (uint32_t y = 0; y < h; y++) {
        uint8_t* row = &px[size_t(y) * w * 4];
        const uint8_t* from = bgra + y * pitch;
        if (!rgba16) std::memcpy(row, from, size_t(w) * 4);
        // the high byte of each channel
        for (uint32_t x = 0; rgba16 && x < w * 4; x++) row[x] = from[(x % 4 == 0 ? x + 2 : x % 4 == 2 ? x - 2 : x) * 2 + 1];
        for (uint32_t x = 0; x < w; x++) row[x * 4 + 3] = 0xFF;  // alpha means nothing
    }
    std::thread([path = NextPath(), w, h, px = std::move(px)] { WritePng(path, w, h, px); }).detach();
}

}  // namespace gpu
