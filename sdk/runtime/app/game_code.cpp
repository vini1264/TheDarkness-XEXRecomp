// First-start build of <exe>.dll: xex_recomp, clang and lld
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cwctype>
#include <fstream>
#include <string_view>
#include <thread>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "core/input.h"
#include "core/log.h"
#include "cpu/dispatch.h"
#include "hook_exports.h"
#include "image_symbols.h"
#include "gpu/recipes.h"
#include "kernel/disc.h"
#include "xdk/shader_files.h"

extern const char kImageSha1[];

namespace app {

namespace {

namespace fs = std::filesystem;

struct Image {
    std::wstring exe;
    std::string xex;
    fs::path config;
    std::wstring module;  // host DLL of a title DLL ([xex] modules)
};

// same flags as the CMake build
constexpr wchar_t kClangFlags[] =
    L"-target x86_64-pc-windows-msvc -fms-compatibility-version=19.40 -std=c++20 -O2 -march=native "
    L"-ffp-contract=off -fno-math-errno -mno-stack-arg-probe -fno-strict-aliasing -DNDEBUG -DPPC_GAME_CODE "
    L"-nostdinc -nostdinc++ -w -mllvm -inline-threshold=500";
constexpr wchar_t kLinkFlags[] = L"/dll /noentry /nodefaultlib /machine:x64 /opt:noicf";
constexpr uint64_t kJobMemory = 512ull << 20;
constexpr uint64_t kGigabyte = 1ull << 30;
constexpr uint64_t kDiskNeeded = kGigabyte;
constexpr uint64_t kDiskPerModule = 128ull << 20;

struct Palette {
    COLORREF background;
    COLORREF text;
    COLORREF dim;
    COLORREF bar_empty;
    COLORREF bar_full;
    COLORREF lit_text;
};

COLORREF Pick(uint32_t argb, COLORREF fallback) {
    return argb ? RGB(argb >> 16 & 0xFF, argb >> 8 & 0xFF, argb & 0xFF) : fallback;
}

Palette GamePalette() {
    const WindowColours& c = kGame.compiler_colours;
    COLORREF background = Pick(c.background, RGB(10, 11, 10));
    return {background, Pick(c.text, RGB(227, 232, 219)), Pick(c.dim, RGB(145, 153, 138)),
            Pick(c.bar_empty, RGB(28, 33, 26)), Pick(c.bar_full, RGB(145, 158, 130)), Pick(c.lit_text, background)};
}

COLORREF Blend(COLORREF a, COLORREF b, float t) {
    auto mix = [t](int x, int y) { return BYTE(x + (y - x) * t + 0.5f); };
    return RGB(mix(GetRValue(a), GetRValue(b)), mix(GetGValue(a), GetGValue(b)), mix(GetBValue(a), GetBValue(b)));
}

enum class Stage { Translating, Compiling, Linking, Ready };

struct Progress {
    std::atomic<Stage> stage{Stage::Translating};
    std::atomic<uint64_t> bytes_done{0};
    std::atomic<uint64_t> bytes_total{0};
    std::atomic<uint32_t> files_done{0};
    std::atomic<uint32_t> files_total{0};
    std::atomic<uint32_t> first_wave{1};
    std::atomic<int64_t> compile_start{0};
    std::atomic<bool> cancel{false};
};

Progress g_progress;
std::wstring g_failure;
HWND g_window = nullptr;
bool g_start = false;
bool g_delete_compiler = false;
bool g_others_unbuilt = false;   // another executable still needs the compiler folder
Palette g_colours;
// 0..1 hover fade
struct Glow {
    float start = 0;
    float exit = 0;
    float toggle = 0;
};
Glow g_glow;
bool g_pad = false;
constexpr float kFadeMs = 120.0f;
uint64_t g_compiler_bytes = 0;
constexpr UINT kBuildDone = WM_APP + 1;

int64_t NowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

fs::path CompilerDir() { return ExeDir() / "compiler"; }

// config whose [xex] library is this DLL
fs::path ConfigFor(const std::wstring& exe) {
    std::error_code ec;
    for (auto& e : fs::directory_iterator(CompilerDir() / "config", ec)) {
        try {
            toml::table t = toml::parse_file(e.path().string());
            if (t["xex"]["release_of"]) continue;
            if (fs::path(t["xex"]["library"].value_or(std::string())) == exe + L".dll") return e.path();
        } catch (const toml::parse_error&) {
        }
    }
    return {};
}

// the title's own DLLs its config lists
void AddModules(const Image& title, std::vector<Image>& images) {
    if (title.config.empty()) return;
    try {
        toml::table t = toml::parse_file(title.config.string());
        const toml::array* modules = t["xex"]["modules"].as_array();
        if (!modules) return;
        for (const toml::node& m : *modules) {
            std::string path = m.value_or(std::string());
            images.push_back({title.exe, path, title.config, fs::path(path).stem().wstring()});
        }
    } catch (const toml::parse_error&) {
    }
}

std::vector<Image> Images() {
    std::vector<Image> images;
    for (auto& [xex, exe] : kGame.images) {
        std::string name = exe;
        std::wstring wide(name.begin(), name.end());
        Image title{wide, xex, ConfigFor(wide)};
        images.push_back(title);
        AddModules(title, images);
    }
    return images;
}

fs::path WorkDir(const Image& image) {
    fs::path work = CompilerDir() / "work" / image.exe;
    return image.module.empty() ? work : work / "modules" / image.module;
}
fs::path CodeDll(const Image& image) {
    return image.module.empty() ? ExeDir() / (image.exe + L".dll") : ExeDir() / "modules" / (image.module + L".dll");
}
// beside the DLL, so deleting the compiler folder keeps it
fs::path StampFile(const Image& image) { return CodeDll(image).replace_extension() += L"_built.txt"; }
bool IsThisExe(const Image& image) {
    wchar_t self[MAX_PATH];
    GetModuleFileNameW(nullptr, self, MAX_PATH);
    return _wcsicmp(fs::path(self).stem().c_str(), image.exe.c_str()) == 0;
}
std::wstring Quote(const fs::path& path) { return L"\"" + path.wstring() + L"\""; }
fs::path CompileLog() { return ExeDir() / "logs" / "compile.log"; }

bool RecordFailure(const std::wstring& what) {
    g_failure = what;
    LOGE("Game code: %ls", what.c_str());
    return false;
}

struct Target {
    const Image* image = nullptr;
    std::vector<uint8_t> xex;
    std::vector<uint8_t> update;
    std::string stamp;
    std::wstring why;
};

bool StampFor(const Image& image, const std::vector<uint8_t>& xex, const std::vector<uint8_t>& update,
              std::string& stamp) {
    WIN32_FILE_ATTRIBUTE_DATA exe{};
    fs::path path = ExeDir() / (image.exe + L".exe");
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &exe)) return false;
    uint64_t size = (uint64_t(exe.nFileSizeHigh) << 32) | exe.nFileSizeLow;
    uint64_t time = (uint64_t(exe.ftLastWriteTime.dwHighDateTime) << 32) | exe.ftLastWriteTime.dwLowDateTime;
    stamp = std::to_string(size) + " " + std::to_string(time) + " " + Sha1(xex);
    if (!update.empty()) stamp += " " + Sha1(update);
    return true;
}

// reads an exported string from the file without loading the DLL
bool ExportedString(const fs::path& dll, const char* name, std::string& out) {
    std::ifstream f(dll, std::ios::binary);
    auto read = [&](uint64_t at, void* to, size_t n) {
        f.clear();
        f.seekg(std::streamoff(at));
        return bool(f.read(static_cast<char*>(to), std::streamsize(n)));
    };
    IMAGE_DOS_HEADER dos{};
    IMAGE_NT_HEADERS64 nt{};
    if (!read(0, &dos, sizeof(dos)) || dos.e_magic != IMAGE_DOS_SIGNATURE || !read(dos.e_lfanew, &nt, sizeof(nt)) ||
        nt.Signature != IMAGE_NT_SIGNATURE || nt.OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC)
        return false;
    std::vector<IMAGE_SECTION_HEADER> sections(nt.FileHeader.NumberOfSections);
    uint64_t at = uint64_t(dos.e_lfanew) + offsetof(IMAGE_NT_HEADERS64, OptionalHeader) + nt.FileHeader.SizeOfOptionalHeader;
    if (!read(at, sections.data(), sections.size() * sizeof(IMAGE_SECTION_HEADER))) return false;
    auto offset = [&](uint32_t rva, uint64_t& file) {
        for (const IMAGE_SECTION_HEADER& s : sections) {
            if (rva >= s.VirtualAddress && rva < s.VirtualAddress + std::max(s.Misc.VirtualSize, s.SizeOfRawData)) {
                file = uint64_t(s.PointerToRawData) + (rva - s.VirtualAddress);
                return rva - s.VirtualAddress < s.SizeOfRawData;
            }
        }
        return false;
    };
    const IMAGE_DATA_DIRECTORY& dir = nt.OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    IMAGE_EXPORT_DIRECTORY exports{};
    uint64_t file = 0;
    if (!dir.VirtualAddress || !offset(dir.VirtualAddress, file) || !read(file, &exports, sizeof(exports))) return false;
    std::string wanted(name);
    for (DWORD i = 0; i < exports.NumberOfNames; i++) {
        uint32_t name_rva = 0;
        uint16_t ordinal = 0;
        uint32_t data_rva = 0;
        char text[64] = {};
        if (!offset(exports.AddressOfNames + i * 4, file) || !read(file, &name_rva, 4) || !offset(name_rva, file) ||
            !read(file, text, std::min<size_t>(sizeof(text) - 1, wanted.size() + 1)) || wanted != text)
            continue;
        if (!offset(exports.AddressOfNameOrdinals + i * 2, file) || !read(file, &ordinal, 2) ||
            !offset(exports.AddressOfFunctions + ordinal * 4u, file) || !read(file, &data_rva, 4) ||
            !offset(data_rva, file))
            return false;
        out.clear();
        char c = 0;
        while (out.size() < 256 && read(file + out.size(), &c, 1) && c) out += c;
        return true;
    }
    return false;
}

// "" for none
std::string BuiltUpdate(const fs::path& dll) {
    std::string sha1;
    return ExportedString(dll, "PPCUpdate", sha1) ? sha1 : "";
}

bool BuiltForThisExe(const fs::path& dll) {
    std::string key;
    return ExportedString(dll, "PPCSymbolsKey", key) && key == IMAGE_SYMBOLS_KEY;
}

// build.bat's DLL: current when newer than the exe
bool Current(Target& target) {
    std::wstring exe = target.image->exe + L".exe";
    std::wstring dll = target.image->exe + L".dll";
    std::wstring update_changed = target.update.empty() ? L"the title update was taken out of assets since " + dll + L" was built"
                                                        : L"a title update was put in assets since " + dll + L" was built";
    std::error_code ec;
    fs::file_time_type built = fs::last_write_time(CodeDll(*target.image), ec);
    if (ec) {
        target.why = dll + L" is not there";
        return false;
    }
    if (IsThisExe(*target.image) && !BuiltForThisExe(CodeDll(*target.image))) {
        target.why = dll + L" was built for another build of " + exe;
        return false;
    }
    std::ifstream f(StampFile(*target.image));
    if (!f) {
        if (target.image->xex == IMAGE_XEX && Sha1(target.xex) != kImageSha1) {
            target.why = L"the game in assets is another release than " + dll + L" was built from";
            return false;
        }
        if (built <= fs::last_write_time(ExeDir() / exe, ec)) {
            target.why = exe + L" is newer than " + dll;
            return false;
        }
        if (BuiltUpdate(CodeDll(*target.image)) == (target.update.empty() ? "" : Sha1(target.update))) return true;
        target.why = update_changed;
        return false;
    }
    std::string line;
    if (std::getline(f, line) && line == target.stamp) return true;
    auto words = [](const std::string& s) {
        std::vector<std::string> w;
        for (size_t i = 0; i < s.size();) {
            size_t end = s.find(' ', i);
            if (end == std::string::npos) end = s.size();
            w.push_back(s.substr(i, end - i));
            i = end + 1;
        }
        return w;
    };
    std::vector<std::string> was = words(line), now = words(target.stamp);
    if (was.size() < 3 || was[0] != now[0] || was[1] != now[1]) target.why = exe + L" is not the one " + dll + L" was built for";
    else if (was[2] != now[2]) target.why = L"the game in assets is not the one " + dll + L" was built from";
    else target.why = update_changed;
    return false;
}

bool ReadXex(const GameFiles& game, const char* name, std::vector<uint8_t>& out) {
    if (std::string_view(name) == IMAGE_XEX) {
        out = game.xex;
        return true;
    }
    std::ifstream f(game.dir / name, std::ios::binary);
    if (f) {
        out.assign(std::istreambuf_iterator<char>(f), {});
        return true;
    }
    std::string on_disc = name;
    std::replace(on_disc.begin(), on_disc.end(), '/', '\\');
    const kernel::Disc* disc = kernel::MountedDisc();
    return disc && disc->Load(on_disc, out);
}

std::vector<Target> StaleTargets(const GameFiles& game, std::vector<Image>& images) {
    std::vector<Target> stale;
    for (Image& image : images) {
        Target target{&image};
        if (!ReadXex(game, image.xex.c_str(), target.xex)) {
            LOGR("Game code: no %s in the game files, %ls is not built", image.xex.c_str(),
                 CodeDll(image).filename().c_str());
            continue;
        }
        if (game.config && image.xex == IMAGE_XEX) image.config = CompilerDir() / "config" / game.config;
        if (image.module.empty()) target.update = game.update;
        if (!StampFor(image, target.xex, target.update, target.stamp) || Current(target)) continue;
        LOGR("Game code: %ls.dll is out of date: %ls", image.exe.c_str(), target.why.c_str());
        stale.push_back(std::move(target));
    }
    return stale;
}

struct Job {
    fs::path source;
    fs::path object;
    uint64_t bytes = 0;
};

uint32_t PartitionCount(const Image& image) {
    try {
        toml::table t = toml::parse_file(image.config.string());
        if (image.module.empty()) return uint32_t(t["xex"]["partitions"].value_or(int64_t(0)));
        return uint32_t(t["xex"]["module_partitions"].value_or(int64_t(16)));
    } catch (const toml::parse_error&) {
        return 0;
    }
}

fs::file_time_type SharedInputsTime(const Image& image) {
    std::error_code ec;
    fs::file_time_type newest = fs::last_write_time(WorkDir(image) / "ppc_recomp_shared.h", ec);
    newest = std::max(newest, fs::last_write_time(CompilerDir() / "clang.exe", ec));
    for (auto& e : fs::recursive_directory_iterator(CompilerDir() / "include", ec))
        newest = std::max(newest, e.last_write_time(ec));
    return newest;
}

void AddJobs(const Image& image, std::vector<Job>& jobs) {
    fs::path work = WorkDir(image);
    std::vector<std::string> names{"ppc_func_mapping"};
    for (uint32_t i = 0; i < PartitionCount(image); i++) names.push_back("ppc_recomp." + std::to_string(i));
    fs::file_time_type shared = SharedInputsTime(image);
    for (const std::string& name : names) {
        Job job{work / (name + ".cpp"), work / (name + ".obj")};
        std::error_code ec;
        job.bytes = fs::file_size(job.source, ec);
        fs::file_time_type built = fs::last_write_time(job.object, ec);
        if (!ec && built > shared && built > fs::last_write_time(job.source, ec)) continue;
        jobs.push_back(std::move(job));
    }
}

// one per logical CPU, limited by free memory
size_t Slots() {
    MEMORYSTATUSEX mem{sizeof(mem)};
    GlobalMemoryStatusEx(&mem);
    size_t by_memory = size_t(mem.ullAvailPhys / kJobMemory);
    size_t by_cpu = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return std::clamp<size_t>(std::min(by_memory, by_cpu), 1, MAXIMUM_WAIT_OBJECTS);
}

// job object: everything ends with this process
class Processes {
public:
    Processes() {
        job_ = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
        limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limit, sizeof(limit));
        SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
        DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE;
        DWORD attributes = FILE_ATTRIBUTE_NORMAL;
        log_ = CreateFileW(CompileLog().c_str(), FILE_APPEND_DATA, share, &inherit, CREATE_ALWAYS, attributes, nullptr);
    }
    ~Processes() {
        CloseHandle(job_);
        if (log_ != INVALID_HANDLE_VALUE) CloseHandle(log_);
    }

    // output to logs\compile.log
    HANDLE Start(std::wstring command, const fs::path& dir) {
        STARTUPINFOW si{sizeof(si)};
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = log_;
        si.hStdError = log_;
        PROCESS_INFORMATION pi{};
        DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | BELOW_NORMAL_PRIORITY_CLASS;
        if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, flags, nullptr, dir.c_str(), &si, &pi)) {
            LOGE("game code: could not start %ls (%lu)", command.c_str(), GetLastError());
            return nullptr;
        }
        AssignProcessToJobObject(job_, pi.hProcess);
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        return pi.hProcess;
    }

    // 0 on a clean exit
    static DWORD ExitCode(HANDLE process) {
        DWORD code = 1;
        GetExitCodeProcess(process, &code);
        CloseHandle(process);
        return code;
    }
    static bool Succeeded(HANDLE process) { return ExitCode(process) == 0; }

    // false when cancelled
    bool WaitAll(std::vector<HANDLE>& processes) {
        while (WaitForMultipleObjects(DWORD(processes.size()), processes.data(), TRUE, 250) == WAIT_TIMEOUT)
            if (g_progress.cancel) return Cancel();
        return true;
    }

    bool Cancel() {
        TerminateJobObject(job_, 1);
        return false;
    }

private:
    HANDLE job_ = nullptr;
    HANDLE log_ = INVALID_HANDLE_VALUE;
};

bool Translate(std::vector<Target>& targets, Processes& run) {
    std::vector<HANDLE> processes;
    for (Target& target : targets) {
        fs::path work = WorkDir(*target.image);
        fs::path xex = work / fs::path(target.image->xex).filename();
        std::ofstream(xex, std::ios::binary).write(reinterpret_cast<const char*>(target.xex.data()), target.xex.size());
        std::wstring command = Quote(CompilerDir() / "xex_recomp.exe") + L" " + Quote(target.image->config);
        command += L" " + Quote(xex) + L" " + Quote(work);
        command += L" --xdk " + Quote(CompilerDir() / "xdk");
        if (!target.image->module.empty()) command += L" --module";
        if (!target.update.empty()) {
            fs::path update = work / "title_update";
            std::ofstream(update, std::ios::binary)
                .write(reinterpret_cast<const char*>(target.update.data()), target.update.size());
            command += L" --update " + Quote(update);
        }
        HANDLE process = run.Start(command, work);
        if (!process) return RecordFailure(L"xex_recomp.exe could not be started.");
        processes.push_back(process);
    }
    if (!run.WaitAll(processes)) return false;
    bool ok = true;
    constexpr DWORD kDllNotFound = 0xC0000135;
    const wchar_t* missing_runtime = L"xex_recomp.exe needs msvcp140.dll and vcruntime140.dll beside it in the compiler folder. Extract the whole release again, then start the game.";
    for (size_t i = 0; i < processes.size(); i++) {
        DWORD code = Processes::ExitCode(processes[i]);
        const std::string xex = fs::path(targets[i].image->xex).filename().string();
        if (code == kDllNotFound) ok = RecordFailure(missing_runtime);
        else if (code) ok = RecordFailure(L"Translating " + std::wstring(xex.begin(), xex.end()) + L" failed.");
    }
    return ok;
}

std::wstring CompileCommand(const Job& job) {
    fs::path include = CompilerDir() / "include";
    std::wstring command = Quote(CompilerDir() / "clang.exe") + L" " + kClangFlags;
    command += L" -isystem " + Quote(include / "freestanding") + L" -I" + Quote(include) + L" -c ";
    return command + job.source.filename().wstring() + L" -o " + job.object.filename().wstring() + L".tmp";
}

// written beside, then renamed
bool FinishJob(const Job& job, HANDLE process) {
    std::wstring name = job.source.parent_path().filename().wstring() + L"\\" + job.source.filename().wstring();
    if (!Processes::Succeeded(process)) return RecordFailure(L"Compiling " + name + L" failed.");
    fs::path temp = job.object;
    temp += ".tmp";
    std::error_code ec;
    fs::rename(temp, job.object, ec);
    if (ec) return RecordFailure(L"Saving the compiled " + name + L" failed.");
    g_progress.bytes_done += job.bytes;
    g_progress.files_done++;
    return true;
}

// biggest files first
bool Compile(std::vector<Job>& jobs, Processes& run) {
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.bytes > b.bytes; });
    size_t slots = Slots();
    LOGR("Game code: compiling %zu files, %zu at a time", jobs.size(), slots);
    for (const Job& job : jobs) g_progress.bytes_total += job.bytes;
    g_progress.files_total = uint32_t(jobs.size());
    g_progress.first_wave = uint32_t(std::min(slots, jobs.size()));
    g_progress.compile_start = NowMs();
    g_progress.stage = Stage::Compiling;

    std::vector<HANDLE> running;
    std::vector<const Job*> running_jobs;
    size_t next = 0;
    while (next < jobs.size() || !running.empty()) {
        for (; running.size() < slots && next < jobs.size(); next++) {
            HANDLE process = run.Start(CompileCommand(jobs[next]), jobs[next].source.parent_path());
            if (!process) {
                RecordFailure(L"clang.exe could not be started.");
                return run.Cancel();
            }
            running.push_back(process);
            running_jobs.push_back(&jobs[next]);
        }
        DWORD wait = WaitForMultipleObjects(DWORD(running.size()), running.data(), FALSE, 250);
        if (g_progress.cancel) return run.Cancel();
        if (wait == WAIT_TIMEOUT) continue;
        size_t done = wait - WAIT_OBJECT_0;
        if (done >= running.size()) {
            RecordFailure(L"Waiting on the compilers failed.");
            return run.Cancel();
        }
        if (!FinishJob(*running_jobs[done], running[done])) return run.Cancel();
        running.erase(running.begin() + done);
        running_jobs.erase(running_jobs.begin() + done);
    }
    return true;
}

bool Link(const Target& target, Processes& run) {
    const Image& image = *target.image;
    fs::path work = WorkDir(image);
    std::wstring command = Quote(CompilerDir() / "lld-link.exe") + L" " + kLinkFlags + L" /def:exports.def";
    command += L" /implib:code.lib /out:" + Quote(CodeDll(image));
    command += L" " + Quote(CompilerDir() / (image.exe + L".lib")) + L" ppc_func_mapping.obj";
    for (uint32_t i = 0; i < PartitionCount(image); i++) command += L" ppc_recomp." + std::to_wstring(i) + L".obj";
    std::wstring dll = CodeDll(image).filename().wstring();
    std::vector<HANDLE> process{run.Start(command, work)};
    if (!process[0]) return RecordFailure(L"lld-link.exe could not be started.");
    if (!run.WaitAll(process)) return false;
    if (!Processes::Succeeded(process[0])) {
        std::wstring hint = L" If the game is already running, close it, then start it again.";
        return RecordFailure(L"Linking " + dll + L" failed." + hint);
    }
    std::ofstream(StampFile(image)) << target.stamp << "\n";
    return true;
}

bool Build(std::vector<Target>& targets) {
    Processes run;
    if (!Translate(targets, run)) return false;
    std::vector<Job> jobs;
    for (const Target& target : targets) AddJobs(*target.image, jobs);
    if (!Compile(jobs, run)) return false;
    g_progress.stage = Stage::Linking;
    for (const Target& target : targets)
        if (!Link(target, run)) return false;
    return true;
}

// empty when nothing blocks the build
std::wstring Blocker(const std::vector<Target>& targets) {
    for (const wchar_t* tool : {L"clang.exe", L"lld-link.exe", L"xex_recomp.exe"}) {
        std::error_code ec;
        if (fs::exists(CompilerDir() / tool, ec)) continue;
        std::wstring why = targets.empty() ? std::wstring() : targets[0].why;
        if (!why.empty()) why[0] = wchar_t(std::towupper(why[0]));
        if (!why.empty())
            return L"The game's code has to be prepared again: " + why +
                   L".\n\nThat needs the compiler folder, which is missing or incomplete. Extract the whole release "
                   L"again, then start the game.";
            return L"The compiler folder is missing files. Extract the whole release again, then start the game.";
    }
    for (const Target& target : targets) {
        if (target.image->config.empty())
            return L"The compiler folder is missing files. Extract the whole release again, then start the game.";
        std::error_code ec;
        fs::create_directories(CodeDll(*target.image).parent_path(), ec);
        if (!ec) fs::create_directories(WorkDir(*target.image), ec);
        if (ec)
            return L"The game's folder cannot be written to. Move it somewhere you can write to, such as Documents.";
    }
    auto is_module = [](const Target& t) { return !t.image->module.empty(); };
    uint64_t needed = kDiskNeeded + std::count_if(targets.begin(), targets.end(), is_module) * kDiskPerModule;
    ULARGE_INTEGER free{};
    if (GetDiskFreeSpaceExW(CompilerDir().c_str(), &free, nullptr, nullptr) && free.QuadPart < needed) {
        std::wstring gigabytes = std::to_wstring((needed + kGigabyte - 1) / kGigabyte);
        return L"Preparing the game needs " + gigabytes + L" GB of free space on the drive it is on.";
    }
    return {};
}

bool DeleteWarns() { return g_delete_compiler && g_others_unbuilt; }

std::wstring StageText() {
    switch (g_progress.stage.load()) {
        case Stage::Translating:
            return L"Translating the game's code";
        case Stage::Compiling:
            return L"Compiling the game's code, file " +
                   std::to_wstring(std::min(g_progress.files_done + 1, g_progress.files_total.load())) + L" of " +
                   std::to_wstring(g_progress.files_total);
        case Stage::Linking:
            return L"Linking the game's code";
        default:
            if (DeleteWarns()) return L"To compile it later you must extract the release again.";
            return L"Start the game now?";
    }
}

std::wstring TimeLeftText() {
    if (g_progress.stage != Stage::Compiling) return {};
    uint64_t done = g_progress.bytes_done;
    if (g_progress.files_done < g_progress.first_wave || !done) return L"Working out the time left";
    double elapsed = double(NowMs() - g_progress.compile_start);
    double left = elapsed * double(g_progress.bytes_total - done) / double(done);
    int minutes = int(left / 60000.0 + 0.5);
    if (minutes < 1) return L"Less than a minute left";
    return L"About " + std::to_wstring(minutes) + (minutes == 1 ? L" minute left" : L" minutes left");
}

float Fraction() {
    switch (g_progress.stage.load()) {
        case Stage::Translating:
            return 0.0f;
        case Stage::Compiling:
            return g_progress.bytes_total ? float(g_progress.bytes_done) / float(g_progress.bytes_total) : 0.0f;
        default:
            return 1.0f;
    }
}

void DrawLine(HDC dc, RECT row, const std::wstring& text, COLORREF color, UINT align) {
    SetTextColor(dc, color);
    DrawTextW(dc, text.c_str(), int(text.size()), &row, align | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX);
}

void FillBox(HDC dc, const RECT& box, COLORREF color) {
    HBRUSH brush = CreateSolidBrush(color);
    FillRect(dc, &box, brush);
    DeleteObject(brush);
}

struct Layout {
    RECT heading;
    RECT stage;
    RECT bar;
    RECT bottom;
    RECT start;
    RECT exit;
    RECT delete_toggle;
};

Layout Arrange(const RECT& client, int unit) {
    Layout l;
    l.heading = {client.left + unit, client.top + unit, client.right - unit, client.top + unit * 3};
    l.stage = l.heading;
    OffsetRect(&l.stage, 0, unit * 2);
    l.bar = {l.stage.left, l.stage.bottom + unit / 2, l.stage.right, l.stage.bottom + unit / 2 + unit};
    l.bottom = {l.bar.left, l.bar.bottom + unit / 2, l.bar.right, l.bar.bottom + unit / 2 + unit * 2};
    l.exit = {l.bottom.right - unit * 8, l.bottom.top, l.bottom.right, l.bottom.bottom};
    l.start = {l.exit.left - unit * 9, l.bottom.top, l.exit.left - unit, l.bottom.bottom};
    l.delete_toggle = {l.bottom.left, l.bottom.top, l.start.left - unit, l.bottom.bottom};
    return l;
}

std::wstring Label(const std::wstring& text, const wchar_t* button) {
    return g_pad ? text + L" (" + button + L")" : text;
}

void PaintButton(HDC dc, const RECT& box, const std::wstring& text, float glow) {
    FillBox(dc, box, Blend(g_colours.bar_empty, g_colours.bar_full, glow));
    DrawLine(dc, box, text, Blend(g_colours.text, g_colours.lit_text, glow), DT_CENTER);
}

void PaintChoices(HDC dc, const Layout& l, int unit) {
    PaintButton(dc, l.start, Label(L"Start", L"A"), g_glow.start);
    PaintButton(dc, l.exit, Label(L"Exit", L"B"), g_glow.exit);
    int middle = (l.delete_toggle.top + l.delete_toggle.bottom) / 2;
    RECT box{l.delete_toggle.left, middle - unit / 2, l.delete_toggle.left + unit, middle + unit / 2};
    FillBox(dc, box, Blend(g_colours.bar_empty, g_colours.bar_full, g_glow.toggle));
    InflateRect(&box, -unit / 4, -unit / 4);
    if (g_delete_compiler) FillBox(dc, box, Blend(g_colours.bar_full, g_colours.background, g_glow.toggle));
    RECT label = l.delete_toggle;
    label.left += unit * 3 / 2;
    std::wstring megabytes = std::to_wstring(g_compiler_bytes >> 20);
    DrawLine(dc, label, Label(L"Delete the compiler files, " + megabytes + L" MB", L"X"), g_colours.text, DT_LEFT);
}

void Paint(HDC dc, const RECT& client, int unit) {
    Layout l = Arrange(client, unit);
    bool ready = g_progress.stage == Stage::Ready;
    FillBox(dc, client, g_colours.background);
    SetBkMode(dc, TRANSPARENT);
    const wchar_t* heading = ready ? L"The game is ready." : L"Preparing the game for this PC. This only happens once.";
    if (ready && DeleteWarns()) heading = L"Warning: the other executable is not compiled yet.";
    DrawLine(dc, l.heading, heading, g_colours.text, DT_LEFT);
    DrawLine(dc, l.stage, StageText(), g_colours.dim, DT_LEFT);
    FillBox(dc, l.bar, g_colours.bar_empty);
    RECT filled = l.bar;
    filled.right = l.bar.left + LONG(float(l.bar.right - l.bar.left) * Fraction());
    FillBox(dc, filled, g_colours.bar_full);
    if (ready) {
        PaintChoices(dc, l, unit);
        return;
    }
    DrawLine(dc, l.bottom, std::to_wstring(int(Fraction() * 100.0f)) + L"%", g_colours.dim, DT_LEFT);
    DrawLine(dc, l.bottom, TimeLeftText(), g_colours.dim, DT_RIGHT);
}

int Unit(HWND hwnd) { return MulDiv(10, GetDpiForWindow(hwnd), 96); }

using PaintFn = void (*)(HDC dc, const RECT& client, int unit);

// double buffered
void PaintWindow(HWND hwnd, PaintFn paint) {
    PAINTSTRUCT ps;
    HDC dc = BeginPaint(hwnd, &ps);
    RECT client;
    GetClientRect(hwnd, &client);
    HDC memory = CreateCompatibleDC(dc);
    HBITMAP bitmap = CreateCompatibleBitmap(dc, client.right, client.bottom);
    HGDIOBJ old_bitmap = SelectObject(memory, bitmap);
    HGDIOBJ old_font = SelectObject(memory, reinterpret_cast<HFONT>(GetWindowLongPtrW(hwnd, GWLP_USERDATA)));
    paint(memory, client, Unit(hwnd));
    BitBlt(dc, 0, 0, client.right, client.bottom, memory, 0, 0, SRCCOPY);
    SelectObject(memory, old_font);
    SelectObject(memory, old_bitmap);
    DeleteObject(bitmap);
    DeleteDC(memory);
    EndPaint(hwnd, &ps);
}

uint64_t CompilerBytes() {
    uint64_t bytes = 0;
    std::error_code ec;
    for (auto& e : fs::recursive_directory_iterator(CompilerDir(), ec))
        if (e.is_regular_file(ec)) bytes += e.file_size(ec);
    return bytes;
}

void DeleteCompiler() {
    std::error_code ec;
    fs::remove_all(CompilerDir(), ec);
    if (ec) LOGE("Game code: deleting the compiler folder failed: %s", ec.message().c_str());
    else LOGR("Game code: compiler folder deleted");
}

void ToggleDelete() { g_delete_compiler = !g_delete_compiler; }

void DestroyWithFont(HWND hwnd) {
    DeleteObject(reinterpret_cast<HFONT>(GetWindowLongPtrW(hwnd, GWLP_USERDATA)));
    DestroyWindow(hwnd);
}

void CloseWindowWith(HWND hwnd, bool start) {
    g_start = start;
    if (g_progress.stage == Stage::Ready && g_delete_compiler) DeleteCompiler();
    DestroyWithFont(hwnd);
}

void OnClick(HWND hwnd, LPARAM lp) {
    if (g_progress.stage != Stage::Ready) return;
    RECT client;
    GetClientRect(hwnd, &client);
    Layout l = Arrange(client, Unit(hwnd));
    POINT at{short(LOWORD(lp)), short(HIWORD(lp))};
    if (PtInRect(&l.start, at)) CloseWindowWith(hwnd, true);
    else if (PtInRect(&l.exit, at)) CloseWindowWith(hwnd, false);
    else if (PtInRect(&l.delete_toggle, at)) ToggleDelete();
}

float Approach(float glow, bool lit, float step) {
    return lit ? std::min(glow + step, 1.0f) : std::max(glow - step, 0.0f);
}

void UpdateReadyPage(HWND hwnd) {
    static int64_t last = NowMs();
    int64_t now = NowMs();
    float step = float(now - last) / kFadeMs;
    last = now;
    g_pad = input::AnyConnected();
    POINT at;
    GetCursorPos(&at);
    bool over = WindowFromPoint(at) == hwnd;
    ScreenToClient(hwnd, &at);
    RECT client;
    GetClientRect(hwnd, &client);
    Layout l = Arrange(client, Unit(hwnd));
    g_glow.start = Approach(g_glow.start, over && PtInRect(&l.start, at), step);
    g_glow.exit = Approach(g_glow.exit, over && PtInRect(&l.exit, at), step);
    g_glow.toggle = Approach(g_glow.toggle, over && PtInRect(&l.delete_toggle, at), step);
}

void PollController(HWND hwnd) {
    static uint16_t held = 0;
    uint16_t now = input::HeldOnAnyController();
    uint16_t pressed = now & ~held;
    held = now;
    if (g_progress.stage != Stage::Ready) return;
    if (pressed & input::kX) ToggleDelete();
    if (pressed & input::kA) CloseWindowWith(hwnd, true);
    else if (pressed & input::kB) CloseWindowWith(hwnd, false);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    bool ready = g_progress.stage == Stage::Ready;
    switch (msg) {
        case WM_PAINT:
            PaintWindow(hwnd, Paint);
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_TIMER:
            if (ready) UpdateReadyPage(hwnd);
            InvalidateRect(hwnd, nullptr, FALSE);
            PollController(hwnd);
            return 0;
        case WM_LBUTTONUP:
            OnClick(hwnd, lp);
            return 0;
        case WM_KEYDOWN:
            if (ready && wp == VK_SPACE) ToggleDelete();
            if (ready && (wp == VK_RETURN || wp == VK_ESCAPE)) CloseWindowWith(hwnd, wp == VK_RETURN);
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_CLOSE: {
            if (ready) {
                CloseWindowWith(hwnd, false);
                return 0;
            }
            const wchar_t* question = L"Stop preparing the game? What is done so far is kept, and the next start carries on.";
            if (MessageBoxW(hwnd, question, kGame.title, MB_YESNO | MB_ICONQUESTION) == IDYES) g_progress.cancel = true;
            return 0;
        }
        case kBuildDone:
            if (!wp) {
                CloseWindowWith(hwnd, false);
                return 0;
            }
            g_compiler_bytes = CompilerBytes();
            FlashWindow(hwnd, TRUE);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

HWND OpenWindow(WNDPROC proc, const wchar_t* class_suffix, int height) {
    g_colours = GamePalette();
    HINSTANCE inst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = proc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    std::wstring class_name = std::wstring(kGame.name) + class_suffix;
    wc.lpszClassName = class_name.c_str();
    RegisterClassExW(&wc);
    UINT dpi = GetDpiForSystem();
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT r{0, 0, MulDiv(520, dpi, 96), MulDiv(height, dpi, 96)};
    AdjustWindowRectExForDpi(&r, style, FALSE, 0, dpi);
    int w = r.right - r.left;
    int h = r.bottom - r.top;
    int x = (GetSystemMetrics(SM_CXSCREEN) - w) / 2;
    int y = (GetSystemMetrics(SM_CYSCREEN) - h) / 2;
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, kGame.title, style, x, y, w, h, nullptr, nullptr, inst, nullptr);
    NONCLIENTMETRICSW metrics{sizeof(metrics)};
    SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, sizeof(metrics), &metrics, 0, dpi);
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, LONG_PTR(CreateFontIndirectW(&metrics.lfMessageFont)));
    SetTimer(hwnd, 1, 16, nullptr);
    ShowWindow(hwnd, SW_SHOW);
    return hwnd;
}

std::wstring CompileLogTail() {
    constexpr size_t kTailBytes = 1500;
    std::ifstream f(CompileLog(), std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::streamoff size = f.tellg();
    std::streamoff start = size > std::streamoff(kTailBytes) ? size - std::streamoff(kTailBytes) : 0;
    std::string tail(size_t(size - start), '\0');
    f.seekg(start);
    f.read(tail.data(), std::streamsize(tail.size()));
    if (start) tail.erase(0, tail.find('\n') + 1);
    int length = MultiByteToWideChar(CP_UTF8, 0, tail.data(), int(tail.size()), nullptr, 0);
    std::wstring text(size_t(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, tail.data(), int(tail.size()), text.data(), length);
    return text;
}

void ShowFailure() {
    std::wstring text = L"Preparing the game failed. " + g_failure;
    if (std::wstring tail = CompileLogTail(); !tail.empty()) text += L"\n\nThe last lines of the log:\n\n" + tail;
    text += L"\n\nThe full details are in logs\\compile.log.";
    MessageBoxW(nullptr, text.c_str(), kGame.title, MB_ICONERROR);
}


struct ShaderProgress {
    std::atomic<size_t> done{0};
    std::atomic<size_t> failed{0};
    size_t total = 0;
    std::atomic<const char*> renderer{""};
    std::atomic<bool> cancel{false};
    int64_t start = 0;
    unsigned threads = 1;
};
ShaderProgress g_shaders;
constexpr UINT kShadersDone = WM_APP + 2;

const wchar_t* RendererLabel(const char* name) {
    std::string_view n = name;
    if (n == "D3D12") return L"Direct3D 12";
    if (n == "D3D11") return L"Direct3D 11";
    return L"Vulkan";
}

std::wstring ShaderTimeLeft() {
    size_t done = g_shaders.done;
    if (done < g_shaders.threads || !done) return L"Working out the time left";
    double elapsed = double(NowMs() - g_shaders.start);
    double left = elapsed * double(g_shaders.total - done) / double(done);
    int minutes = int(left / 60000.0 + 0.5);
    if (minutes < 1) return L"Less than a minute left";
    return L"About " + std::to_wstring(minutes) + (minutes == 1 ? L" minute left" : L" minutes left");
}

void PaintShaders(HDC dc, const RECT& client, int unit) {
    Layout l = Arrange(client, unit);
    FillBox(dc, client, g_colours.background);
    SetBkMode(dc, TRANSPARENT);
    DrawLine(dc, l.heading, L"Preparing the game's shaders for this PC. This only happens once.", g_colours.text,
             DT_LEFT);
    size_t done = g_shaders.done;
    std::wstring stage = std::wstring(L"Building shaders for ") + RendererLabel(g_shaders.renderer) + L", " +
                         std::to_wstring(std::min(done + 1, g_shaders.total)) + L" of " +
                         std::to_wstring(g_shaders.total);
    DrawLine(dc, l.stage, stage, g_colours.dim, DT_LEFT);
    float fraction = g_shaders.total ? float(done) / float(g_shaders.total) : 1.0f;
    FillBox(dc, l.bar, g_colours.bar_empty);
    RECT filled = l.bar;
    filled.right = l.bar.left + LONG(float(l.bar.right - l.bar.left) * fraction);
    FillBox(dc, filled, g_colours.bar_full);
    DrawLine(dc, l.bottom, std::to_wstring(int(fraction * 100.0f)) + L"%", g_colours.dim, DT_LEFT);
    DrawLine(dc, l.bottom, ShaderTimeLeft(), g_colours.dim, DT_RIGHT);
}

LRESULT CALLBACK ShaderProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_PAINT:
            PaintWindow(hwnd, PaintShaders);
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_TIMER:
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_CLOSE: {
            const wchar_t* question =
                L"Start the game without the rest of the shaders? It builds them as it runs, which can make it "
                L"stutter at first. The next start carries on here.";
            if (MessageBoxW(hwnd, question, kGame.title, MB_YESNO | MB_ICONQUESTION) == IDYES) g_shaders.cancel = true;
            return 0;
        }
        case kShadersDone:
            DestroyWithFont(hwnd);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

unsigned ShaderThreads() {
    constexpr uint64_t kBuildBytes = 256ull << 20;
    unsigned cores = std::max(std::thread::hardware_concurrency(), 1u);
    MEMORYSTATUSEX m{sizeof(m)};
    uint64_t by_memory = GlobalMemoryStatusEx(&m) ? m.ullAvailPhys / kBuildBytes : 1;
    return unsigned(std::clamp<uint64_t>(by_memory, 1, cores));
}

}  // namespace

void PrepareShaders(const GameFiles& game) {
    if (kGame.shader_files.empty()) return;
    d3d::AddShaderFiles([&](const char* path, std::vector<uint8_t>& out) {
        std::ifstream f(game.dir / path, std::ios::binary);
        if (f) {
            out.assign(std::istreambuf_iterator<char>(f), {});
            return true;
        }
        const kernel::Disc* disc = kernel::MountedDisc();
        return disc && disc->Load(path, out);
    });
    const gpu::ShaderTarget target = Get().renderer == Renderer::D3D12   ? gpu::ShaderTarget::Dxil
                                     : Get().renderer == Renderer::D3D11 ? gpu::ShaderTarget::Dxbc
                                                                         : gpu::ShaderTarget::Spirv;
    if (gpu::SourcesPrepared(target)) return;
    int64_t start = NowMs();
    g_shaders.threads = ShaderThreads();
    std::vector<gpu::SourceBuild> builds = gpu::SourceBuilds(target, g_shaders.threads, true);
    LOGR("Shaders: %zu builds missing for %s, found in %lld ms", builds.size(), RendererName(Get().renderer),
         static_cast<long long>(NowMs() - start));
    if (builds.empty()) {
        gpu::MarkSourcesPrepared(target);
        return;
    }
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
    g_shaders.total = builds.size();
    g_shaders.start = NowMs();
    g_shaders.renderer = builds.front().renderer;
    HWND window = OpenWindow(ShaderProc, L"Shaders", 130);
    std::atomic<size_t> next = 0;
    std::vector<std::thread> threads;
    std::atomic<unsigned> running = g_shaders.threads;
    for (unsigned t = 0; t < g_shaders.threads; t++) {
        threads.emplace_back([&] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            for (size_t i; !g_shaders.cancel && (i = next++) < builds.size();) {
                g_shaders.renderer = builds[i].renderer;
                if (!gpu::RunSourceBuild(builds[i])) g_shaders.failed++;
                g_shaders.done++;
            }
            if (--running == 0) PostMessageW(window, kShadersDone, 0, 0);
        });
    }
    MSG msg;
    while (IsWindow(window) && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    for (std::thread& t : threads) t.join();
    SetThreadExecutionState(ES_CONTINUOUS);
    LOGR("Shaders: %zu of %zu built (%zu failed) on %u threads in %lld ms%s", g_shaders.done.load(), builds.size(),
         g_shaders.failed.load(), g_shaders.threads, static_cast<long long>(NowMs() - g_shaders.start),
         g_shaders.cancel ? ", stopped" : "");
    if (!g_shaders.cancel && !g_shaders.failed) gpu::MarkSourcesPrepared(target);
}

namespace {

// false when failed, stopped or exited
bool BuildWithWindow(std::vector<Target>& targets) {
    if (std::wstring blocker = Blocker(targets); !blocker.empty()) {
        MessageBoxW(nullptr, blocker.c_str(), kGame.title, MB_ICONERROR);
        return false;
    }
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
    input::Init();
    g_window = OpenWindow(WndProc, L"GameCode", 130);
    bool ok = false;
    std::thread worker([&] {
        ok = Build(targets);
        if (ok) g_progress.stage = Stage::Ready;
        PostMessageW(g_window, kBuildDone, ok, 0);
    });
    MSG msg;
    while (IsWindow(g_window) && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    worker.join();
    SetThreadExecutionState(ES_CONTINUOUS);
    if (!ok && !g_progress.cancel) ShowFailure();
    return ok && g_start;
}

struct ChoicePage {
    const wchar_t* heading = nullptr;
    std::vector<std::wstring> labels;
    std::vector<float> glow;
    int picked = -1;
};
ChoicePage g_page;
constexpr uint16_t kChoiceButtons[] = {input::kA, input::kX, input::kY};
constexpr const wchar_t* kChoiceButtonNames[] = {L"A", L"X", L"Y"};
constexpr int kChoiceHeight = 80;

RECT ChoiceBox(const RECT& client, int unit, int i) {
    int n = int(g_page.labels.size());
    int width = (client.right - client.left - unit * (n + 1)) / n;
    int left = client.left + unit + i * (width + unit);
    return {left, client.top + unit * 4, left + width, client.top + unit * 7};
}

void PaintChoicePage(HDC dc, const RECT& client, int unit) {
    FillBox(dc, client, g_colours.background);
    SetBkMode(dc, TRANSPARENT);
    RECT heading{client.left + unit, client.top + unit, client.right - unit, client.top + unit * 3};
    DrawLine(dc, heading, g_page.heading, g_colours.text, DT_LEFT);
    for (int i = 0; i < int(g_page.labels.size()); i++) {
        std::wstring label = i < int(std::size(kChoiceButtons)) ? Label(g_page.labels[i], kChoiceButtonNames[i])
                                                                 : g_page.labels[i];
        PaintButton(dc, ChoiceBox(client, unit, i), label, g_page.glow[i]);
    }
}

void Pick(HWND hwnd, int choice) {
    g_page.picked = choice;
    DestroyWithFont(hwnd);
}

// -1 none
int ChoiceAt(HWND hwnd, POINT at) {
    RECT client;
    GetClientRect(hwnd, &client);
    for (int i = 0; i < int(g_page.labels.size()); i++) {
        RECT box = ChoiceBox(client, Unit(hwnd), i);
        if (PtInRect(&box, at)) return i;
    }
    return -1;
}

void UpdateChoices(HWND hwnd) {
    static int64_t last = NowMs();
    int64_t now = NowMs();
    float step = float(now - last) / kFadeMs;
    last = now;
    g_pad = input::AnyConnected();
    POINT at;
    GetCursorPos(&at);
    bool over = WindowFromPoint(at) == hwnd;
    ScreenToClient(hwnd, &at);
    int lit = over ? ChoiceAt(hwnd, at) : -1;
    for (int i = 0; i < int(g_page.glow.size()); i++) g_page.glow[i] = Approach(g_page.glow[i], i == lit, step);
}

void PollChoiceController(HWND hwnd) {
    static uint16_t held = 0;
    uint16_t now = input::HeldOnAnyController();
    uint16_t pressed = now & ~held;
    held = now;
    if (pressed & input::kB) return Pick(hwnd, -1);
    for (int i = 0; i < int(std::min(g_page.labels.size(), std::size(kChoiceButtons))); i++) {
        if (pressed & kChoiceButtons[i]) return Pick(hwnd, i);
    }
}

LRESULT CALLBACK ChoiceProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_PAINT:
            PaintWindow(hwnd, PaintChoicePage);
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_TIMER:
            UpdateChoices(hwnd);
            InvalidateRect(hwnd, nullptr, FALSE);
            PollChoiceController(hwnd);
            return 0;
        case WM_LBUTTONUP:
            if (int i = ChoiceAt(hwnd, {short(LOWORD(lp)), short(HIWORD(lp))}); i >= 0) Pick(hwnd, i);
            return 0;
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE) Pick(hwnd, -1);
            else if (wp >= '1' && wp < WPARAM('1' + g_page.labels.size())) Pick(hwnd, int(wp - '1'));
            return 0;
        case WM_CLOSE:
            Pick(hwnd, -1);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

}  // namespace

int Choose(const wchar_t* heading, const std::vector<std::wstring>& choices) {
    if (choices.empty()) return -1;
    g_page = {heading, choices, std::vector<float>(choices.size(), 0.0f), -1};
    input::Init();
    HWND hwnd = OpenWindow(ChoiceProc, L"Choice", kChoiceHeight);
    MSG msg;
    while (IsWindow(hwnd) && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return g_page.picked;
}

bool PrepareGameCode(const GameFiles& game) {
    // one build at a time across instances
    std::wstring mutex_name = std::wstring(kGame.name) + L"-GameCode";
    HANDLE lock = CreateMutexW(nullptr, FALSE, mutex_name.c_str());
    WaitForSingleObject(lock, INFINITE);
    std::vector<Image> images = Images();
    std::vector<Target> stale = StaleTargets(game, images);
    auto others = std::remove_if(stale.begin(), stale.end(), [](const Target& t) { return !IsThisExe(*t.image); });
    g_others_unbuilt = others != stale.end();
    stale.erase(others, stale.end());
    for (const Target& target : stale) LOGR("Game code: building %ls", CodeDll(*target.image).filename().c_str());
    bool built = stale.empty() || BuildWithWindow(stale);
    ReleaseMutex(lock);
    CloseHandle(lock);
    if (!built) return false;
    for (const Image& image : images)
        if (image.module.empty() && IsThisExe(image) && dispatch::Load(CodeDll(image))) return true;
    MessageBoxW(nullptr, L"The game's code could not be loaded, see the log in the logs folder.", kGame.title,
                MB_ICONERROR);
    return false;
}

}  // namespace app
