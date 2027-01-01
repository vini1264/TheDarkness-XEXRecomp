// Host window, message loop and crash dumps
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <timeapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <csignal>
#include <cwchar>
#include <mutex>
#include <string>
#include <thread>

#include <imgui.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "core/diag.h"
#include "core/input.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/capture.h"
#include "image_symbols.h"
#include "kernel/kernel.h"
#include "xdk/sound_capture.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace app {

namespace {

HWND g_hwnd = nullptr;
constexpr UINT kApplyDisplay = WM_APP + 1, kOpenWindow = WM_APP + 2;
bool g_mode_changed = false;
std::wstring g_mode_device;
std::string g_monitor;  // the monitor setting the window was last placed by
bool g_apply_posted = false;
std::atomic<uint32_t> g_refresh{0};

// on the window thread, not per frame
void ReadRefreshRate() {
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    DEVMODEW mode{};
    mode.dmSize = sizeof(mode);
    bool ok = GetMonitorInfoW(MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTOPRIMARY), &mi) &&
              EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &mode) && mode.dmDisplayFrequency > 1;
    g_refresh = ok ? mode.dmDisplayFrequency : 0;
}

LONG WINAPI WriteCrashDump(EXCEPTION_POINTERS* e) {
    // no guest memory in the dump; registers go to the log
    if (kernel::Thread* t = kernel::Current(); e && t && t->ctx) {
        auto* r = e->ExceptionRecord;
        LOGE("exception %08lX at %p on guest thread %X", r->ExceptionCode, r->ExceptionAddress, t->id);
        if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2) {
            uint64_t va = r->ExceptionInformation[1], g = uint64_t(reinterpret_cast<uintptr_t>(kernel::g_base));
            LOGE("  %s %llX, guest %08llX", r->ExceptionInformation[0] ? "write" : "read", (unsigned long long)va,
                 (unsigned long long)(va - g));
        }
        kernel::LogGuestStack(*t->ctx, 64);
    }
    auto dir = ExeDir() / "CrashDumps";
    CreateDirectoryW(dir.c_str(), nullptr);
    SYSTEMTIME t;
    GetLocalTime(&t);
    wchar_t name[64];
    swprintf(name, 64, L"%ls.%04u.%02u.%02u_%02u.%02u.%02u.dmp", kGame.name, t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute,
             t.wSecond);
    HANDLE f = CreateFileW((dir / name).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return EXCEPTION_CONTINUE_SEARCH;
    MINIDUMP_EXCEPTION_INFORMATION info{GetCurrentThreadId(), e, FALSE};
    MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f,
                      MINIDUMP_TYPE(MiniDumpWithDataSegs | MiniDumpWithHandleData | MiniDumpWithThreadInfo |
                                    MiniDumpWithUnloadedModules | MiniDumpWithIndirectlyReferencedMemory),
                      e ? &info : nullptr, nullptr, nullptr);
    CloseHandle(f);
    logx::Flush();
    return EXCEPTION_CONTINUE_SEARCH;
}

void DumpThreads() {
    // nothing presented since the last F3: the title hangs
    if (gpu::g_capture.exchange(true)) {
        SYSTEMTIME t;
        GetLocalTime(&t);
        wchar_t name[32];
        swprintf(name, 32, L"hang_%02u.%02u.%02u", t.wHour, t.wMinute, t.wSecond);
        kernel::WriteState(gpu::CaptureFolder(0).parent_path() / name);
    }
    for (auto& t : kernel::Threads()) {
        if (!t->ctx) continue;
        LOGR("thread %X", t->id);
        kernel::LogGuestStack(*t->ctx, 32);
    }
}

MONITORINFOEXW WindowMonitorInfo() {
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTOPRIMARY), &mi);
    return mi;
}

RECT MonitorRect(const std::string& device) {
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(static_cast<HMONITOR>(FindMonitor(device)), &mi);
    return mi.rcMonitor;
}

// only on change, so a window dragged elsewhere stays there
void FollowMonitorSetting() {
    std::string monitor;
    {
        std::lock_guard lock(UiLock());
        monitor = Get().monitor;
    }
    if (monitor == g_monitor) return;
    g_monitor = monitor;
    RECT r = MonitorRect(monitor);
    SetWindowPos(g_hwnd, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
}

void ApplyNow() {
    const Settings& s = Get();
    if (g_mode_changed) {
        ChangeDisplaySettingsExW(g_mode_device.c_str(), nullptr, nullptr, 0, nullptr);
        g_mode_changed = false;
    }
    FollowMonitorSetting();
    MONITORINFOEXW mi = WindowMonitorInfo();
    Mode out = Output();
    LONG_PTR visible = IsWindowVisible(g_hwnd) ? WS_VISIBLE : 0;
    DEVMODEW desktop{};
    desktop.dmSize = sizeof(desktop);
    EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &desktop);
    // desktop size: no mode switch (it would blank)
    if (s.display_mode == DisplayMode::Fullscreen && s.width && s.height &&
        (s.width != desktop.dmPelsWidth || s.height != desktop.dmPelsHeight)) {
        DEVMODEW dm{};
        dm.dmSize = sizeof(dm);
        dm.dmPelsWidth = s.width;
        dm.dmPelsHeight = s.height;
        dm.dmFields = DM_PELSWIDTH | DM_PELSHEIGHT;
        g_mode_changed = ChangeDisplaySettingsExW(mi.szDevice, &dm, nullptr, CDS_FULLSCREEN, nullptr) == DISP_CHANGE_SUCCESSFUL;
        g_mode_device = mi.szDevice;
        mi = WindowMonitorInfo();
    }
    if (s.display_mode == DisplayMode::Windowed) {
        RECT r{0, 0, LONG(out.width), LONG(out.height)};
        AdjustWindowRectExForDpi(&r, WS_OVERLAPPEDWINDOW, FALSE, 0, GetDpiForWindow(g_hwnd));
        int w = r.right - r.left, h = r.bottom - r.top;
        const RECT& a = mi.rcWork;
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, WS_OVERLAPPEDWINDOW | visible);
        SetWindowPos(g_hwnd, HWND_NOTOPMOST, a.left + (a.right - a.left - w) / 2, a.top + (a.bottom - a.top - h) / 2, w, h,
                     SWP_FRAMECHANGED);
    } else {
        const RECT& m = mi.rcMonitor;
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, WS_POPUP | visible);
        SetWindowPos(g_hwnd, HWND_NOTOPMOST, m.left, m.top, m.right - m.left, m.bottom - m.top, SWP_FRAMECHANGED);
    }
    ReadRefreshRate();
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    // hide the cursor before ImGui sets its arrow
    if (msg == WM_SETCURSOR && input::MouseHeld() && LOWORD(lp) == HTCLIENT) {
        SetCursor(input::CursorShown() ? LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)) : nullptr);
        return TRUE;
    }
    {
        std::lock_guard lock(UiLock());
        if (ImGui::GetCurrentContext()) {
            ImGuiIO& io = ImGui::GetIO();
            if (input::MouseHeld()) io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
            else io.ConfigFlags &= ~ImGuiConfigFlags_NoMouseCursorChange;
            if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return 1;
        }
    }
    input::NoteKey(msg, wp, lp);
    if (intptr_t result = 0; input::PcMessage(hwnd, msg, wp, lp, &result)) return result;
    if (intptr_t result = 0; kGame.message && kGame.message(hwnd, msg, wp, lp, &result)) return result;
    switch (msg) {
        case WM_KEYDOWN:
            if (wp == VK_F3 && !(HIWORD(lp) & KF_REPEAT)) {
                DumpThreads();
                if (diag::kDebug) WriteCrashDump(nullptr);
            }
            if (wp == VK_F4 && !(HIWORD(lp) & KF_REPEAT)) {
                sound::Toggle();
                if (sound::g_on) kernel::WriteState(sound::Folder());
            }
            return 0;
        case WM_ACTIVATE:
            if (LOWORD(wp) == WA_INACTIVE) {
                // minimize to the desktop mode on focus loss, restore on return
                if (g_mode_changed && !kernel::g_relaunching) {
                    ChangeDisplaySettingsExW(g_mode_device.c_str(), nullptr, nullptr, 0, nullptr);
                    g_mode_changed = false;
                    ShowWindow(hwnd, SW_MINIMIZE);
                }
            } else if (Get().display_mode == DisplayMode::Fullscreen && Get().width && Get().height && !g_mode_changed &&
                       IsWindowVisible(hwnd) && !g_apply_posted) {
                // once: a second apply flipped the mode back and forth
                g_apply_posted = true;
                PostMessageW(hwnd, kApplyDisplay, 0, 0);
            }
            break;
        case kApplyDisplay:
            if (IsIconic(hwnd)) ShowWindow(hwnd, SW_RESTORE);
            ApplyNow();
            g_apply_posted = false;
            return 0;
        case kOpenWindow:
            CloseSplash();
            if (wp) ApplyNow();
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            return 0;
        case WM_DISPLAYCHANGE:
            DisplayChanged();
            ReadRefreshRate();
            break;
        case WM_EXITSIZEMOVE:
            ReadRefreshRate();
            break;
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

}  // namespace

std::filesystem::path ExeDir() {
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    return std::filesystem::path(p).parent_path();
}

int Instance() {
    static const int n = [] {
        const wchar_t* p = std::wcsstr(GetCommandLineW(), L"--instance");
        return p ? std::max(0, std::min(8, _wtoi(p + 10))) : 0;
    }();
    return n;
}

void* Window() { return g_hwnd; }

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

void ApplyDisplay() {
    DisplayChanged();
    PostMessageW(g_hwnd, kApplyDisplay, 0, 0);
}
void OpenGameWindow(bool apply) { SendMessageW(g_hwnd, kOpenWindow, apply, 0); }

namespace {

uint32_t RefreshRate() { return g_refresh.load(std::memory_order_relaxed); }

using Clock = std::chrono::steady_clock;
std::atomic<int64_t> g_swap_ns{0};
Clock::time_point g_pace_in, g_pace_out;

double Ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

std::atomic<uint32_t> g_title_rate{0};

}  // namespace

void SetTitleRate(uint32_t rate) { g_title_rate = rate; }

uint32_t TitleRate() { return kGame.title_frame_rate ? g_title_rate.load() : 0; }

void NoteSwap() {
    static Clock::time_point last;
    auto now = Clock::now();
    if (last.time_since_epoch().count()) g_swap_ns = (now - last).count();
    last = now;
}

// one CSV row per present
void Presented() {
    if (!Get().frame_log) return;
    static std::mutex lock;
    static std::string rows;
    static Clock::time_point start, prev, ended;
    static Renderer renderer = Get().renderer;
    static bool opened = [] {
        FILE* f = _wfopen((ExeDir() / "logs" / "frametimes.csv").c_str(), L"w");
        if (!f) return false;
        std::fprintf(f, "# refresh %u, fps_cap %u, vsync %d, %s\n", RefreshRate(), Get().fps_cap, Get().vsync,
                     RendererName(Get().renderer));
        std::fprintf(f, "time_ms,frame_ms,pace_ms,present_ms,game_ms,render_ms,gpu_wait_ms,gpu_ms,game_wait_ms,draws\n");
        start = prev = g_pace_out;
        ended = g_pace_in;
        // disk writes off the render thread: a flush here stalled frames
        std::thread([f] {
            std::string out;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                {
                    std::lock_guard guard(lock);
                    out.swap(rows);
                }
                std::fwrite(out.data(), 1, out.size(), f);
                std::fflush(f);
                out.clear();
            }
        }).detach();
        return true;
    }();
    if (!opened) return;
    auto now = Clock::now();
    double idle = g_cost.idle_ns.exchange(0) / 1e6;
    double gpu_wait = g_cost.gpu_wait_ns.exchange(0) / 1e6;
    double render = std::max(Ms(g_pace_in - ended) - idle - gpu_wait, 0.0);
    char row[192];
    int n = std::snprintf(row, sizeof(row), "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u\n", Ms(g_pace_out - start),
                          Ms(g_pace_out - prev), Ms(g_pace_out - g_pace_in), Ms(now - g_pace_out),
                          g_swap_ns.load() / 1e6, render, gpu_wait, TakeGpuMs(),
                          g_cost.game_wait_ns.exchange(0) / 1e6, g_cost.draws.exchange(0));
    prev = g_pace_out;
    ended = now;
    std::lock_guard guard(lock);
    if (std::exchange(renderer, Get().renderer) != Get().renderer)
        rows.append("# ").append(RendererName(renderer)).append("\n");
    rows.append(row, size_t(n));
}

void Pace() {
    using clock = Clock;
    static clock::time_point next = clock::now();
    uint32_t cap = Get().fps_cap;
    if (cap == kFpsCapRefresh) cap = TitleRate() ? TitleRate() : RefreshRate();
    // rate - rate^2/3600 (138 at 144 Hz)
    if (cap == kFpsCapVrr) cap = RefreshRate() - RefreshRate() * RefreshRate() / 3600;
    auto now = g_pace_in = clock::now();
    if (!cap) {
        next = g_pace_out = now;
        return;
    }
    auto period = std::chrono::nanoseconds(1000000000ull / cap);
    next += period;
    if (next < now - period) next = now;
    // timer then spin; SwitchToThread let loader threads stall frames
    constexpr auto kSpin = std::chrono::microseconds(300);
    if (auto left = next - clock::now(); left > kSpin)
        kernel::SleepHost(std::chrono::duration_cast<std::chrono::nanoseconds>(left - kSpin).count());
    while (clock::now() < next) YieldProcessor();
    g_pace_out = clock::now();
}

}  // namespace app

namespace {

// a sound capture dropped on the executable, empty for a normal start
std::filesystem::path DroppedCapture() {
    std::filesystem::path file;
    if (__argc == 2) file = __wargv[1];
    return file.extension() == sound::kCaptureExtension ? file : std::filesystem::path();
}

int MixDropped(const std::filesystem::path& capture) {
    std::filesystem::path mix = sound::Remix(capture);
    std::wstring text = mix.empty() ? L"The sound capture could not be mixed." : L"Saved " + mix.wstring();
    MessageBoxW(nullptr, text.c_str(), app::kGame.short_title, MB_OK);
    return mix.empty();
}

}  // namespace

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int) {
    SetUnhandledExceptionFilter(app::WriteCrashDump);
    std::signal(SIGABRT, [](int) { app::WriteCrashDump(nullptr); });
    timeBeginPeriod(1);
    // finest timer resolution (0.5 ms on most)
    using SetResolution = LONG(NTAPI*)(ULONG, BOOLEAN, PULONG);
    if (auto set = reinterpret_cast<SetResolution>(
            reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtSetTimerResolution")))) {
        ULONG current = 0;
        set(5000, TRUE, &current);
    }
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    bool relaunched = std::wcsstr(GetCommandLineW(), L"--relaunched") != nullptr;
    std::string log = app::kGame.log;
    if (app::Instance() > 1) log += "-" + std::to_string(app::Instance());
    std::filesystem::path capture = DroppedCapture();
    logx::Init((app::ExeDir() / "logs").string(), log, relaunched || !capture.empty());
    app::Load();
    if (app::kGame.init) app::kGame.init();
    if (relaunched && !logx::kVerbose) LOGR("Relaunched: %s", IMAGE_XEX);
    else if (capture.empty()) app::LogSystem();

    app::GameFiles game;
    if (!app::FindGame(game)) return 1;
    app::FindLanguages(game);
    if (!app::PrepareGameCode(game)) return 1;
    if (!capture.empty()) return MixDropped(capture);
    gpu::g_gamma_textures = !app::kGame.no_gamma_textures;
    gpu::g_title_depth = app::kGame.title_depth;
    app::PrepareShaders(game);

    app::HoldHandedFrame();
    bool splash = app::OpenSplash();

    WNDCLASSEXW wc{sizeof(wc)};
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = app::WndProc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    wc.lpszClassName = app::kGame.name;
    RegisterClassExW(&wc);
    app::g_monitor = app::Get().monitor;
    RECT start = app::MonitorRect(app::g_monitor);
    app::g_hwnd = CreateWindowExW(0, wc.lpszClassName, app::kGame.title, WS_POPUP, start.left, start.top,
                                  start.right - start.left, start.bottom - start.top, nullptr, nullptr, inst, nullptr);
    app::ReadRefreshRate();
    if (app::HandingOver()) {
        app::ApplyNow();
    } else if (!splash) {
        app::ApplyNow();
        ShowWindow(app::g_hwnd, SW_SHOW);
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    ImGui_ImplWin32_Init(app::g_hwnd);

    input::Init();
    input::AttachWindow(app::g_hwnd);
    if (app::kGame.window) app::kGame.window(app::g_hwnd);
    std::wstring hdd = app::Instance() > 1 ? L"hdd" + std::to_wstring(app::Instance()) : L"hdd";
    if (app::Instance())
        SetWindowTextW(app::g_hwnd, (std::wstring(app::kGame.title) + L" [" + std::to_wstring(app::Instance()) + L"]").c_str());
    if (!kernel::Boot(game.xex, game.update, IMAGE_XEX, game.dir.string(), (app::ExeDir() / hdd).string())) {
        MessageBoxW(app::g_hwnd, L"The game failed to start, see the log in the logs folder.", app::kGame.short_title,
                    MB_ICONERROR);
        return 1;
    }

    // no screensaver: gamepad input doesn't reset the idle timer
    SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (sound::g_on) sound::Toggle();
    if (app::g_mode_changed) ChangeDisplaySettingsW(nullptr, 0);
    logx::Flush();
    kernel::Shutdown(0);
}
