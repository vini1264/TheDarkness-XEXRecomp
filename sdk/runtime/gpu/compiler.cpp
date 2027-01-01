#include "gpu/compiler.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// IUnknown and IStream, left out by a lean windows.h
#include <objidl.h>
#include <d3dcompiler.h>
#include <dxcapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "app/app.h"
#include "core/log.h"
#include "gpu/embedded.h"

namespace gpu {

namespace {

using Microsoft::WRL::ComPtr;

// raise when the translator's output changes
constexpr uint64_t kCacheVersion = 10;
constexpr uint64_t kCheckSeed = 0x5EC0D0C4EC4ull;  // second hash, so a key collision is a miss
constexpr uint32_t kShaderMagic[kShaderTargets] = {0x4C495844, 0x43425844, 0x56525053};
// raise one when its compiled code changes for the same HLSL
constexpr uint32_t kFileVersions[kShaderTargets] = {kCacheVersion, kCacheVersion, kCacheVersion + 1};
const wchar_t* const kShaderFiles[kShaderTargets] = {L"shaders.bin", L"shaders_dxbc.bin", L"shaders_spirv.bin"};
constexpr uint64_t kMaxShaderFile = 2ull << 30;  // started over past this

// cache\shaders.bin: header, then ShaderRecord + code for each shader the executable lacks
struct FileHeader {
    uint32_t magic;
    uint32_t version;
};

struct Shaders {
    struct Entry {
        uint64_t check;
        size_t offset;
        uint32_t size;
    };
    std::mutex lock;
    bool opened = false;
    std::vector<uint8_t> data;
    std::unordered_map<uint64_t, Entry> index;
    HANDLE file = INVALID_HANDLE_VALUE;
    ShaderTarget target = ShaderTarget::Dxil;
};

struct Job {
    std::function<void()> run;
    const Wanted* wanted = nullptr;
    bool later = false;
    bool idle = false;
};

struct Pool {
    std::mutex lock;
    std::condition_variable wake;
    std::deque<Job> first;
    std::deque<Job> jobs;
    bool started = false;
    bool boost_started = false;
    std::atomic<bool> boost_raises{false};
    std::atomic<uint64_t> boost_until{0};
};

// never freed: build threads may still run at exit
Shaders& S(ShaderTarget target) {
    static Shaders* s[kShaderTargets] = {};
    static std::once_flag made;
    std::call_once(made, [] {
        for (size_t i = 0; i < kShaderTargets; i++) {
            s[i] = new Shaders;
            s[i]->target = ShaderTarget(i);
        }
    });
    return *s[size_t(target)];
}
Pool& P() {
    static Pool* p = new Pool;
    return *p;
}

DxcCreateInstanceProc LoadDxc() {
    HMODULE m = LoadLibraryW(L"dxcompiler.dll");
    auto create = m ? reinterpret_cast<DxcCreateInstanceProc>(GetProcAddress(m, "DxcCreateInstance")) : nullptr;
    if (!create) LOGE("dxcompiler.dll was not found beside the exe, shaders cannot be built");
    return create;
}

// one per thread: not thread safe
IDxcCompiler3* ThreadCompiler() {
    static DxcCreateInstanceProc create = LoadDxc();
    thread_local ComPtr<IDxcCompiler3> compiler;
    if (!compiler && create) create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler));
    return compiler.Get();
}

bool Compile(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& dxil) {
    IDxcCompiler3* compiler = ThreadCompiler();
    if (!compiler) return false;
    DxcBuffer src{hlsl.data(), hlsl.size(), DXC_CP_UTF8};
    // IEEE strict, so the same microcode rounds the same everywhere
    const wchar_t* args[] = {L"-E", L"main", L"-T", profile, L"-HV", L"2021", L"-O3", L"-Gis", L"-Qstrip_debug",
                             L"-Qstrip_reflect"};
    ComPtr<IDxcResult> result;
    if (FAILED(compiler->Compile(&src, args, UINT32(std::size(args)), nullptr, IID_PPV_ARGS(&result)))) {
        return false;
    }
    HRESULT status = E_FAIL;
    result->GetStatus(&status);
    if (FAILED(status)) {
        ComPtr<IDxcBlobUtf8> err;
        result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&err), nullptr);
        LOGE("shader compile failed: %s", err && err->GetStringLength() ? err->GetStringPointer() : "?");
        return false;
    }
    ComPtr<IDxcBlob> obj;
    result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr);
    if (!obj) return false;
    auto* p = static_cast<const uint8_t*>(obj->GetBufferPointer());
    dxil.assign(p, p + obj->GetBufferSize());
    return true;
}

// SPIR-V words and enumerants
constexpr size_t kSpirvHeaderWords = 5;
constexpr uint32_t kOpUndef = 1;
constexpr uint32_t kOpTypeVoid = 19;
constexpr uint32_t kOpTypeFloat = 22;
constexpr uint32_t kOpConstant = 43;
constexpr uint32_t kOpConstantComposite = 44;
constexpr uint32_t kOpConstantNull = 46;
constexpr uint32_t kOpDecorate = 71;
constexpr uint32_t kOpVectorShuffle = 79;
constexpr uint32_t kOpCompositeConstruct = 80;
constexpr uint32_t kOpCompositeExtract = 81;
constexpr uint32_t kOpCompositeInsert = 82;
constexpr uint32_t kOpFNegate = 127;
constexpr uint32_t kOpFAdd = 129;
constexpr uint32_t kOpFSub = 131;
constexpr uint32_t kOpFMul = 133;
constexpr uint32_t kOpFDiv = 136;
constexpr uint32_t kOpVectorTimesScalar = 142;
constexpr uint32_t kOpDot = 148;
constexpr uint32_t kOpSelect = 169;
constexpr uint32_t kFlat = 14;
constexpr uint32_t kNoContraction = 42;
constexpr uint32_t kPerVertex = 5285;

std::vector<uint32_t> Words(const std::vector<uint8_t>& spirv) {
    std::vector<uint32_t> words(spirv.size() / sizeof(uint32_t));
    std::memcpy(words.data(), spirv.data(), spirv.size());
    return words;
}

void SetWords(std::vector<uint8_t>& spirv, const std::vector<uint32_t>& words) {
    spirv.resize(words.size() * sizeof(uint32_t));
    std::memcpy(spirv.data(), words.data(), spirv.size());
}

// DXC also marks these Flat, which crashes RADV
void DropPerVertexFlat(std::vector<uint8_t>& spirv) {
    std::vector<uint32_t> words = Words(spirv);
    auto decorates = [&](size_t at, uint32_t decoration) {
        return (words[at] & 0xFFFF) == kOpDecorate && words[at + 2] == decoration;
    };

    std::unordered_set<uint32_t> per_vertex;
    for (size_t at = kSpirvHeaderWords; at < words.size(); at += words[at] >> 16) {
        if (decorates(at, kPerVertex)) per_vertex.insert(words[at + 1]);
    }
    if (per_vertex.empty()) return;

    std::vector<uint32_t> kept(words.begin(), words.begin() + kSpirvHeaderWords);
    size_t next = 0;
    for (size_t at = kSpirvHeaderWords; at < words.size(); at = next) {
        next = at + (words[at] >> 16);
        if (decorates(at, kFlat) && per_vertex.contains(words[at + 1])) continue;
        kept.insert(kept.end(), words.begin() + at, words.begin() + next);
    }
    SetWords(spirv, kept);
}

// keeps drivers from fusing kKnownMultiply into sums
void KeepRounding(std::vector<uint8_t>& spirv) {
    using Ids = std::unordered_set<uint32_t>;
    struct Sum {
        uint32_t id;
        uint32_t of[2];
    };
    std::vector<uint32_t> words = Words(spirv);
    std::unordered_map<uint32_t, uint32_t> part;     // value to the one it is part of
    std::unordered_map<uint32_t, uint32_t> negated;  // value to the one it negates
    std::unordered_map<uint32_t, const uint32_t*> selects;
    std::vector<Sum> sums;
    std::vector<uint32_t> marked;
    Ids zeros;
    Ids undefined;
    Ids products;  // of other multiplies and divides
    size_t types = 0;
    for (size_t at = kSpirvHeaderWords; at < words.size(); at += words[at] >> 16) {
        uint32_t op = words[at] & 0xFFFF;
        if (!types && op >= kOpTypeVoid && op <= kOpTypeFloat) types = at;
        if ((op != kOpUndef && op < kOpConstant) || op == kOpDecorate || words[at] >> 16 < 3) continue;
        uint32_t id = words[at + 2];
        const uint32_t* args = &words[at + 3];
        const uint32_t* end = &words[at] + (words[at] >> 16);
        auto in = [](const Ids& ids) { return [&ids](uint32_t v) { return ids.contains(v); }; };
        switch (op) {
            case kOpConstantNull: zeros.insert(id); [[fallthrough]];
            case kOpUndef: undefined.insert(id); break;
            case kOpConstant:
                if (std::all_of(args, end, [](uint32_t v) { return v == 0; })) zeros.insert(id);
                break;
            case kOpConstantComposite:
                if (std::all_of(args, end, in(zeros))) zeros.insert(id);
                break;
            case kOpSelect: selects[id] = args; break;
            case kOpFMul: {
                auto zero_or = [&](uint32_t v) { return selects.contains(v) && zeros.contains(selects[v][1]); };
                if (zero_or(args[0]) && zero_or(args[1])) marked.push_back(id);
                else products.insert(id);
                break;
            }
            case kOpVectorShuffle:
                if (args[0] == args[1] || undefined.contains(args[1])) part[id] = args[0];
                if (std::any_of(args, args + 2, in(products))) products.insert(id);
                break;
            case kOpCompositeExtract:
                part[id] = args[0];
                if (products.contains(args[0])) products.insert(id);
                break;
            case kOpCompositeInsert:
                if (std::any_of(args, args + 2, in(products))) products.insert(id);
                break;
            case kOpCompositeConstruct:
                if (std::any_of(args, end, in(products))) products.insert(id);
                break;
            case kOpFNegate:
                negated[id] = args[0];
                if (products.contains(args[0])) products.insert(id);
                break;
            case kOpFAdd:
            case kOpFSub: sums.push_back({id, {args[0], args[1]}}); break;
            default:
                if (op == kOpFDiv || (op >= kOpVectorTimesScalar && op <= kOpDot)) products.insert(id);
        }
    }
    if (marked.empty()) return;

    auto whole = [&](uint32_t id) {
        for (auto it = part.find(id); it != part.end(); it = part.find(id)) id = it->second;
        return id;
    };
    std::unordered_map<uint32_t, const Sum*> by_id;
    for (const Sum& s : sums) by_id[s.id] = &s;
    Ids cancels;  // x + y - y, dropped by drivers
    for (const Sum& s : sums) {
        for (int i = 0; i < 2; i++) {
            auto sum = by_id.find(whole(s.of[i]));
            auto minus = negated.find(whole(s.of[1 - i]));
            if (sum == by_id.end() || minus == negated.end()) continue;
            const uint32_t* of = sum->second->of;
            uint32_t taken = whole(minus->second);
            if (whole(of[0]) == taken || whole(of[1]) == taken) cancels.insert({s.id, sum->first});
        }
    }
    for (const Sum& s : sums) {
        bool free = products.contains(s.of[0]) || products.contains(s.of[1]) || cancels.contains(s.id);
        if (!free) marked.push_back(s.id);
    }
    std::vector<uint32_t> marks;
    for (uint32_t id : marked) marks.insert(marks.end(), {3 << 16 | kOpDecorate, id, kNoContraction});
    words.insert(words.begin() + types, marks.begin(), marks.end());
    SetWords(spirv, words);
}

// SPIR-V 1.3, D3D cbuffer layout
bool CompileSpirv(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& spirv) {
    IDxcCompiler3* compiler = ThreadCompiler();
    if (!compiler) return false;
    DxcBuffer src{hlsl.data(), hlsl.size(), DXC_CP_UTF8};
    std::wstring pass_t = std::to_wstring(kSpirvPassTexture);
    std::wstring pass_s = std::to_wstring(kSpirvPassSampler);
    std::wstring pass_u = std::to_wstring(kSpirvPassStorage);
    std::wstring stage_s = std::to_wstring(kSpirvSamplerBinding);
    const wchar_t* args[] = {L"-spirv", L"-E", L"main", L"-T", profile, L"-HV", L"2021", L"-O3",
                             L"-fspv-target-env=vulkan1.3", L"-fvk-use-dx-layout", L"-fvk-use-dx-position-w",
                             L"-fvk-t-shift", pass_t.c_str(), L"0", L"-fvk-s-shift", pass_s.c_str(), L"0",
                             L"-fvk-u-shift", pass_u.c_str(), L"0", L"-fvk-s-shift", stage_s.c_str(), L"1",
                             L"-fvk-s-shift", stage_s.c_str(), L"2", L"-fvk-s-shift", stage_s.c_str(), L"3"};
    ComPtr<IDxcResult> result;
    if (FAILED(compiler->Compile(&src, args, UINT32(std::size(args)), nullptr, IID_PPV_ARGS(&result)))) {
        return false;
    }
    HRESULT status = E_FAIL;
    result->GetStatus(&status);
    if (FAILED(status)) {
        ComPtr<IDxcBlobUtf8> err;
        result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&err), nullptr);
        LOGE("shader compile failed: %s", err && err->GetStringLength() ? err->GetStringPointer() : "?");
        return false;
    }
    ComPtr<IDxcBlob> obj;
    result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr);
    if (!obj) return false;
    auto* p = static_cast<const uint8_t*>(obj->GetBufferPointer());
    spirv.assign(p, p + obj->GetBufferSize());
    DropPerVertexFlat(spirv);
    KeepRounding(spirv);
    return true;
}

// FXC level 3 takes far longer on these shaders
bool CompileFxc(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& dxbc) {
    char target[16] = {};
    for (size_t i = 0; i + 1 < std::size(target) && profile[i]; i++) target[i] = char(profile[i]);
    UINT flags = D3DCOMPILE_IEEE_STRICTNESS;
    ComPtr<ID3DBlob> obj;
    ComPtr<ID3DBlob> err;
    HRESULT hr = D3DCompile(hlsl.data(), hlsl.size(), nullptr, nullptr, nullptr, "main", target, flags, 0, &obj, &err);
    if (FAILED(hr) || !obj) {
        LOGE("shader compile failed: %s", err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        return false;
    }
    auto* p = static_cast<const uint8_t*>(obj->GetBufferPointer());
    dxbc.assign(p, p + obj->GetBufferSize());
    return true;
}

uint64_t KeyOf(const std::string& hlsl, const wchar_t* profile) {
    uint64_t key = Hash64(hlsl.data(), hlsl.size(), kCacheVersion);
    return Hash64(profile, wcslen(profile) * sizeof(wchar_t), key);
}

uint64_t CheckOf(const std::string& hlsl) { return Hash64(hlsl.data(), hlsl.size(), kCheckSeed); }

bool ReadAll(HANDLE h, std::vector<uint8_t>& out) {
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(h, &size) || uint64_t(size.QuadPart) > kMaxShaderFile) return false;
    out.resize(size_t(size.QuadPart));
    DWORD read = 0;
    return out.empty() || (ReadFile(h, out.data(), DWORD(out.size()), &read, nullptr) && read == out.size());
}

// appended whole in one write
void Append(HANDLE h, const void* p, size_t n) {
    OVERLAPPED at{};
    at.Offset = at.OffsetHigh = 0xFFFFFFFF;
    DWORD done = 0;
    WriteFile(h, p, DWORD(n), &done, &at);
}

// the records from at on, up to a broken one
size_t Index(Shaders& s, size_t at) {
    while (s.data.size() - at >= sizeof(ShaderRecord)) {
        ShaderRecord r;
        std::memcpy(&r, s.data.data() + at, sizeof(r));
        size_t code = at + sizeof(r);
        if (r.size > s.data.size() - code || uint32_t(Hash64(s.data.data() + code, r.size)) != r.sum) break;
        s.index[r.key] = {r.check, code, r.size};
        at = code + r.size;
    }
    return at;
}

void Open(Shaders& s) {
    s.opened = true;
    const EmbeddedShaders& own = EmbeddedCache().shaders[size_t(s.target)];
    if (own.size && !Unpack(own.data, own.packed, s.data, own.size)) s.data.clear();
    s.data.resize(Index(s, 0));
    size_t embedded = s.index.size();

    std::filesystem::path path = CacheDir() / kShaderFiles[size_t(s.target)];
    s.file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                         OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (s.file == INVALID_HANDLE_VALUE) {
        LOGE("shader cache: %s cannot be opened (%lu)", path.string().c_str(), GetLastError());
        return;
    }
    const FileHeader want{kShaderMagic[size_t(s.target)], kFileVersions[size_t(s.target)]};
    std::vector<uint8_t> file;
    size_t good = 0;
    if (ReadAll(s.file, file) && file.size() >= sizeof(want) && !std::memcmp(file.data(), &want, sizeof(want))) {
        size_t start = s.data.size();
        s.data.insert(s.data.end(), file.begin() + sizeof(want), file.end());
        s.data.resize(Index(s, start));
        good = sizeof(want) + s.data.size() - start;
    }
    if (good < file.size()) {
        LARGE_INTEGER end;
        end.QuadPart = LONGLONG(good);
        SetFilePointerEx(s.file, end, nullptr, FILE_BEGIN);
        SetEndOfFile(s.file);
    }
    if (!good) Append(s.file, &want, sizeof(want));
    LOGR("shader cache %ls: %zu shaders in the executable, %zu more in the file, %.1f MB",
         kShaderFiles[size_t(s.target)], embedded, s.index.size() - embedded, s.data.size() / 1048576.0);
}

void Add(ShaderTarget target, uint64_t key, uint64_t check, const std::vector<uint8_t>& dxil) {
    ShaderRecord r{key, check, uint32_t(dxil.size()), uint32_t(Hash64(dxil.data(), dxil.size()))};
    Shaders& s = S(target);
    std::lock_guard lock(s.lock);
    size_t at = s.data.size();
    s.data.resize(at + sizeof(r) + r.size);
    std::memcpy(&s.data[at], &r, sizeof(r));
    std::memcpy(&s.data[at + sizeof(r)], dxil.data(), r.size);
    s.index[key] = {check, at + sizeof(r), r.size};
    if (s.file != INVALID_HANDLE_VALUE) Append(s.file, &s.data[at], sizeof(r) + r.size);
}

// shaders before jobs, the one a draw asked for last first
std::pair<int, uint64_t> Rank(const Job& j) {
    if (j.idle) return {-1, 0};
    if (!j.wanted) return {0, 0};
    return {j.later ? 1 : 2, j.wanted->load(std::memory_order_relaxed)};
}

std::function<void()> Take(Pool& p) {
    bool first = !p.first.empty();
    std::deque<Job>& from = first ? p.first : p.jobs;
    auto best = from.begin();
    if (!first) {
        for (auto it = from.begin(); it != from.end(); ++it) {
            if (Rank(*it) > Rank(*best)) best = it;
        }
    }
    std::function<void()> job = std::move(best->run);
    from.erase(best);
    return job;
}

// separate pipeline thread, never behind a shader compile
enum class Builder { Shaders, Pipelines, Boost };

bool Boosted(const Pool& p) { return GetTickCount64() < p.boost_until.load(std::memory_order_relaxed); }

bool Raised(const Pool& p) { return Boosted(p) && p.boost_raises.load(std::memory_order_relaxed); }

bool HasWork(const Pool& p, Builder kind) {
    if (kind == Builder::Boost && !Boosted(p)) return false;
    return !p.first.empty() || ((kind != Builder::Pipelines || Raised(p)) && !p.jobs.empty());
}

// with few threads a low priority never gets a turn
bool FewThreads() { return std::thread::hardware_concurrency() <= 4; }

void Run(Builder kind) {
    SetThreadDescription(GetCurrentThread(), kind == Builder::Pipelines ? L"pipeline build" : L"shader build");
    Pool& p = P();
    int priority = THREAD_PRIORITY_ERROR_RETURN;
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock lock(p.lock);
            p.wake.wait(lock, [&] { return HasWork(p, kind); });
            job = Take(p);
        }
        // below the game's threads unless it waits on the builds
        int want = Raised(p) || FewThreads() ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_BELOW_NORMAL;
        if (want != priority) SetThreadPriority(GetCurrentThread(), want);
        priority = want;
        job();
    }
}

// half the cores; more stuttered the game
int BuildThreads() { return std::clamp(int(std::thread::hardware_concurrency()) / 2 - 2, 1, 6); }

constexpr uint64_t kBuildBytes = 256ull << 20;  // DXC peak memory, with room

int BoostedThreads() {
    int cores = int(std::thread::hardware_concurrency());
    int title_cores = cores <= 4 ? 2 : 1;
    MEMORYSTATUSEX m{sizeof(m)};
    uint64_t by_memory = GlobalMemoryStatusEx(&m) ? m.ullAvailPhys / kBuildBytes : 0;
    return int(std::min<uint64_t>(uint64_t(std::max(cores - title_cores, 0)), by_memory));
}

void Queue(Job job, bool first) {
    Pool& p = P();
    {
        std::lock_guard lock(p.lock);
        if (first) p.first.push_front(std::move(job));
        else p.jobs.push_back(std::move(job));
        if (!p.started) {
            p.started = true;
            int n = BuildThreads();
            for (int i = 0; i < n; i++) std::thread(Run, Builder::Shaders).detach();
            std::thread(Run, Builder::Pipelines).detach();
            LOGR("shader build threads: %d, plus one for pipelines", n);
        }
    }
    p.wake.notify_all();
}

}  // namespace

uint64_t Hash64(const void* data, size_t n, uint64_t seed) {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (n * kMul);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = (h ^ v) * kMul;
        h ^= h >> 29;
    }
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, n - i);
    h = (h ^ tail) * kMul;
    return h ^ (h >> 32);
}

HlslKey KeyHlsl(const std::string& hlsl, const wchar_t* profile) { return {KeyOf(hlsl, profile), CheckOf(hlsl)}; }

bool FindHlsl(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& code, ShaderTarget target) {
    return FindDxil(KeyHlsl(hlsl, profile), code, target);
}

bool FindDxil(const HlslKey& k, std::vector<uint8_t>& code, ShaderTarget target) {
    Shaders& s = S(target);
    std::lock_guard lock(s.lock);
    if (!s.opened) Open(s);
    auto it = s.index.find(k.key);
    if (it == s.index.end() || it->second.check != k.check) return false;
    const uint8_t* p = s.data.data() + it->second.offset;
    code.assign(p, p + it->second.size);
    return true;
}

bool CompileHlsl(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& code, ShaderTarget target) {
    if (FindHlsl(hlsl, profile, code, target)) return true;
    bool made = false;
    if (target == ShaderTarget::Dxbc) made = CompileFxc(hlsl, profile, code);
    if (target == ShaderTarget::Dxil) made = Compile(hlsl, profile, code);
    if (target == ShaderTarget::Spirv) made = CompileSpirv(hlsl, profile, code);
    if (!made) return false;
    Add(target, KeyOf(hlsl, profile), CheckOf(hlsl), code);
    return true;
}

uint64_t ShaderCacheBytes(ShaderTarget target) {
    std::error_code ec;
    uint64_t bytes = std::filesystem::file_size(CacheDir() / kShaderFiles[size_t(target)], ec);
    return ec ? 0 : bytes;
}

std::filesystem::path CacheDir() {
    static const std::filesystem::path dir = [] {
        std::filesystem::path cache = app::ExeDir() / "cache";
        std::filesystem::path share = app::ExeDir() / "share";  // where earlier versions kept these
        std::error_code ec;
        std::filesystem::create_directories(cache, ec);
        for (const wchar_t* name : {L"recipes_all.bin", L"microcode_all.bin"}) {
            if (!std::filesystem::exists(cache / name, ec)) std::filesystem::rename(share / name, cache / name, ec);
        }
        const bool embedded = EmbeddedCache().shaders[0].size != 0;
        for (const wchar_t* name : kShaderFiles) {
            if (embedded) std::filesystem::remove(share / name, ec);
            else if (!std::filesystem::exists(cache / name, ec))
                std::filesystem::rename(share / name, cache / name, ec);
        }
        for (const std::filesystem::path& p : {share, cache}) std::filesystem::remove(p / "shaders_prepared.txt", ec);
        std::filesystem::remove(share, ec);  // only when empty
        return cache;
    }();
    return dir;
}

void Post(std::function<void()> job, bool first) { Queue(Job{std::move(job)}, first); }

void PostIdle(std::function<void()> job) { Queue(Job{std::move(job), nullptr, false, true}, false); }

void Want(Wanted& wanted) {
    uint64_t now = GetTickCount64();
    if (wanted.load(std::memory_order_relaxed) != now) wanted.store(now, std::memory_order_relaxed);
}

void PostShader(std::function<void()> job, const Wanted& wanted, bool later) {
    Queue(Job{std::move(job), &wanted, later}, false);
}

void BoostBuilds(uint32_t ms) {
    Pool& p = P();
    bool waking = false;
    {
        std::lock_guard lock(p.lock);
        waking = !Boosted(p);
        p.boost_until = GetTickCount64() + ms;
        if (!p.boost_started) {
            p.boost_started = true;
            int boosted = BoostedThreads();
            int extra = std::max(boosted - BuildThreads() - 1, 0);
            p.boost_raises = boosted >= BuildThreads() + 1;
            for (int i = 0; i < extra; i++) std::thread(Run, Builder::Boost).detach();
            LOGR("shader build threads: %d more while the title waits on its builds%s", extra,
                 p.boost_raises ? ", at normal priority" : "");
        }
    }
    if (waking) p.wake.notify_all();
}

}  // namespace gpu
