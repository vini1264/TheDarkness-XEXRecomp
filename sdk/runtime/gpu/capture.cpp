#include "gpu/capture.h"

#include <cstdarg>
#include <cstring>
#include <fstream>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>

#include "app/app.h"
#include "core/diag.h"
#include "gpu/backend_common.h"
#include "gpu/texturedumper.h"
#include "kernel/kernel.h"

namespace gpu {

std::filesystem::path CaptureFolder(uint64_t frame) {
    // without XEX_CAPTURE_DIR, beside the exe
    std::filesystem::path root = diag::CaptureDir();
    if (root.empty()) root = app::ExeDir() / "captures";
    return root / ("frame_" + std::to_string(frame));
}

void PrintCallers(std::FILE* out) {
    constexpr int kCallers = 12;
    kernel::Thread* t = kernel::Current();
    if (!t || !t->ctx) return;
    std::fprintf(out, " | thread %X %08X", t->id, uint32_t(t->ctx->lr));
    for (const kernel::GuestFrame& f : kernel::GuestStack(*t->ctx, kCallers)) std::fprintf(out, " %08X", f.returns_to);
}

void CallLog::Open(const std::filesystem::path& dir) {
    Close();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::lock_guard lock(lock_);
    out_ = _wfopen((dir / "calls.txt").c_str(), L"w");
    calls_ = 0;
    on_ = out_ != nullptr;
}

void CallLog::Close() {
    std::lock_guard lock(lock_);
    on_ = false;
    if (out_) std::fclose(std::exchange(out_, nullptr));
}

void CallLog::AddPart(const std::string& text) {
    std::lock_guard lock(lock_);
    if (out_) std::fprintf(out_, "     %s\n", text.c_str());
}

void CallLog::Add(const char* fmt, ...) {
    std::lock_guard lock(lock_);
    if (!out_) return;
    std::fprintf(out_, "%04u ", calls_++);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(out_, fmt, args);
    va_end(args);
    PrintCallers(out_);
    std::fputc('\n', out_);
}

void CapSkip(std::FILE* out, uint32_t step, const State& s, const DrawArgs& a, const char* why) {
    auto hash = [](const Shader* sh) { return static_cast<unsigned long long>(sh ? sh->hash : 0); };
    std::fprintf(out, "%04u skipped draw prim %u count %u, %s: vs code %016llx ps code %016llx\n", step, a.prim, a.count,
                 why, hash(s.vs), hash(s.ps));
}

void CapCode(std::FILE* out, const std::filesystem::path& dir, const char* stage, const Shader& s) {
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(s.hash));
    std::fprintf(out, "     %s code %s", stage, name);
    if (s.info.unknown) std::fprintf(out, " instructions left out %u", s.info.unknown);
    if (s.info.memexport) std::fprintf(out, " exports memory by c%d", s.info.export_stream);
    std::fputc('\n', out);
    std::filesystem::path file = dir / "shaders" / (std::string(name) + ".ucode");
    std::error_code ec;
    if (std::filesystem::exists(file, ec)) return;
    std::filesystem::create_directories(file.parent_path(), ec);
    std::vector<uint32_t> code = s.code;
    for (uint32_t& w : code) w = __builtin_bswap32(w);
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(code.data()), code.size() * 4);
}

void CapExports(std::FILE* out, uint32_t step, const ExportStream& e, uint32_t written) {
    std::fprintf(out, "%04u memory exports read: %u of %u elements written at %08X, format %u\n", step, written, e.count,
                 e.base, e.format);
}

void CapTexture(const std::filesystem::path& dir, const xenos::TextureFetch& t) {
    static std::filesystem::path last;
    static std::unordered_set<std::string> saved;  // of the capture in last, on the render thread
    if (std::exchange(last, dir) != dir) saved.clear();
    const xenos::FormatInfo& info = xenos::Info(t.format);
    if (!t.base || info.convert == xenos::Convert::Unsupported) return;
    xenos::Level top = xenos::Levels(t)[0];
    uint64_t end = uint64_t(top.address) + uint64_t(top.pitch_blocks) * top.rows_blocks * info.bytes;
    if (end > mem::kPhysicalSize || !mem::IsCommitted(mem::VirtualFromPhysical(top.address)) ||
        !mem::IsCommitted(mem::VirtualFromPhysical(uint32_t(end - 1)))) {
        return;
    }
    char name[64];
    std::snprintf(name, sizeof(name), "%08X_%ux%u_%u", t.base, t.width, t.height, uint32_t(t.format));
    if (!saved.insert(name).second) return;
    std::error_code ec;
    std::filesystem::create_directories(dir / "textures", ec);
    texturedumper::Image img{HostTextureFormat(t), t.width, t.height, std::vector<texturedumper::Level>(1)};
    xenos::LoadLevel(Guest(0), t, top, 0, img.levels[0].px, img.levels[0].pitch);
    texturedumper::Save(dir / "textures" / name, std::move(img));
}

void CapNotFinite(std::FILE* out, DXGI_FORMAT format, const uint8_t* rows, size_t pitch, size_t row_bytes, uint32_t count) {
    bool half = format == DXGI_FORMAT_R16G16_FLOAT || format == DXGI_FORMAT_R16G16B16A16_FLOAT;
    size_t size = half ? 2 : 4;
    uint32_t exponent = half ? 0x7C00 : 0x7F800000;
    uint64_t bad = 0;
    size_t first_value = 0;
    uint32_t first_row = 0;
    for (uint32_t y = 0; y < count; y++) {
        for (size_t at = 0; at < row_bytes; at += size) {
            uint32_t v = 0;
            std::memcpy(&v, rows + y * pitch + at, size);
            if ((v & exponent) != exponent) continue;
            if (!bad++) {
                first_value = at / size;
                first_row = y;
            }
        }
    }
    if (!bad) return;
    std::fprintf(out, "     %llu values not finite, first in row %u, value %zu\n", static_cast<unsigned long long>(bad),
                 first_row, first_value);
}

void CapPassed(std::FILE* out, const std::vector<std::pair<uint32_t, uint64_t>>& draws) {
    std::fprintf(out, "host samples each draw passed\n");
    for (auto [step, passed] : draws) {
        std::fprintf(out, "%04u passed %llu\n", step, static_cast<unsigned long long>(passed));
    }
}

}  // namespace gpu
