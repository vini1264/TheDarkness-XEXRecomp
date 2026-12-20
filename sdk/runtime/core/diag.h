#pragma once
#include <cstdlib>
#include <filesystem>

// env var switches, debug builds only
namespace diag {

#ifdef NDEBUG
inline constexpr bool kDebug = false;
#else
inline constexpr bool kDebug = true;
#endif

inline bool Perf() {
    static const bool on = kDebug && std::getenv("XEX_PERF") != nullptr;
    return on;
}

// F3 capture folder, default captures/ beside the exe
inline const std::filesystem::path& CaptureDir() {
    static const std::filesystem::path dir = [] {
#ifdef _WIN32
        const wchar_t* v = _wgetenv(L"XEX_CAPTURE_DIR");
#else
        const char* v = std::getenv("XEX_CAPTURE_DIR");
#endif
        return v ? std::filesystem::path(v) : std::filesystem::path();
    }();
    return dir;
}

}  // namespace diag
