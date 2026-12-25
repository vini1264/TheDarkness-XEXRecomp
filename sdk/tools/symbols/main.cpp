// xex_symbols: names a title's XDK functions and data from signatures
#include <toml++/toml.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "xex/package.h"
#include "xex/xex.h"

namespace fs = std::filesystem;

namespace {

std::string Hex(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%llX", (unsigned long long)v);
    return b;
}

std::string Lower(std::string s) {
    for (auto& c : s) c = char(std::tolower(uint8_t(c)));
    return s;
}

int32_t Sext(uint32_t v, int bits) { return int32_t(v << (32 - bits)) >> (32 - bits); }

// Functions from .pdata and the leaves between them

struct Function {
    uint32_t va = 0;
    uint32_t words = 0;
    bool leaf = false;  // not in .pdata, as it keeps no stack frame
    uint32_t End() const { return va + words * 4; }
};

constexpr uint32_t kBranchCond = 16;
constexpr uint32_t kBranch = 18;
constexpr uint32_t kBlr = 0x4E800020;
constexpr uint32_t kBctr = 0x4E800420;

uint32_t BranchTarget(uint32_t va, uint32_t w) {
    int32_t li = Sext(w & 0x03FFFFFC, 26);
    return (w & 2) ? uint32_t(li) : va + uint32_t(li);
}

bool IsJump(uint32_t w) { return w >> 26 == kBranch && !(w & 1); }

std::vector<uint32_t> Masked(const struct Image& img, const Function& f);
uint64_t Hash(const std::vector<uint32_t>& words);

struct Image {
    xex::Image x;
    std::vector<Function> functions;
    std::vector<uint64_t> hashes;

    bool Load(const fs::path& path, const fs::path& update = {}) {
        std::vector<uint8_t> file;
        std::string err;
        if (!xex::ReadGameFile(path, file)) err = "not there, nor in an arcade package beside it";
        if (!err.empty() || !x.Load(file, err)) {
            std::fprintf(stderr, "%s: %s\n", path.string().c_str(), err.c_str());
            return false;
        }
        if (!update.empty() && !LoadUpdate(path, update)) return false;
        ReadPdata();
        AddLeaves();
        for (const Function& fn : functions) hashes.push_back(Hash(Masked(*this, fn)));
        return true;
    }

    bool LoadUpdate(const fs::path& path, const fs::path& update) {
        std::ifstream f(update, std::ios::binary);
        std::vector<uint8_t> file((std::istreambuf_iterator<char>(f)), {});
        xex::Package package;
        std::string err;
        if (!package.Load(file, err) || !xex::ApplyUpdate(package, path.filename().string(), x, err)) {
            std::fprintf(stderr, "%s: %s\n", update.string().c_str(), file.empty() ? "cannot read" : err.c_str());
            return false;
        }
        return true;
    }

    uint64_t HashOf(const Function& f) const { return hashes[size_t(&f - functions.data())]; }

    // length in bits 8-29
    void ReadPdata() {
        for (uint32_t p = x.pdata; p && p + 8 <= x.pdata + x.pdata_size; p += 8) {
            Function fn{x.U32(p), x.U32(p + 4) >> 8 & 0x3FFFFF};
            if (fn.words && x.IsCode(fn.va) && x.Contains(fn.va, fn.words * 4)) functions.push_back(fn);
        }
        std::sort(functions.begin(), functions.end(), [](auto& a, auto& b) { return a.va < b.va; });
        auto same = [](auto& a, auto& b) { return a.va == b.va; };
        functions.erase(std::unique(functions.begin(), functions.end(), same), functions.end());
    }

    // 0 when there is no jump or return before end
    uint32_t LeafWords(uint32_t va, uint32_t end) const {
        uint32_t past = va;
        for (uint32_t p = va; p < end; p += 4) {
            uint32_t w = Word(p);
            uint32_t to = 0;
            if (w >> 26 == kBranchCond) to = p + uint32_t(Sext(w & 0xFFFC, 16));
            if (IsJump(w)) to = BranchTarget(p, w);
            if (to > p && to < end) past = std::max(past, to);
            bool ends = IsJump(w) || w == kBlr || w == kBctr;
            if (ends && p >= past) return (p - va) / 4 + 1;
        }
        return 0;
    }

    // the code between two .pdata functions, or after the section's last
    void AddLeaves() {
        std::vector<Function> leaves;
        for (size_t i = 0; i < functions.size(); i++) {
            const xex::Section& s = *x.SectionAt(functions[i].va);
            uint32_t end = std::min(s.va + s.size, x.base + uint32_t(x.memory.size()));
            if (i + 1 < functions.size()) end = std::min(end, functions[i + 1].va);
            for (uint32_t va = functions[i].End(); va < end;) {
                bool code = Word(va) >> 26;  // zero in padding and import records
                uint32_t words = code ? LeafWords(va, end) : 1;
                if (!words) break;
                if (code) leaves.push_back({va, words, true});
                va += words * 4;
            }
        }
        functions.insert(functions.end(), leaves.begin(), leaves.end());
        std::sort(functions.begin(), functions.end(), [](auto& a, auto& b) { return a.va < b.va; });
    }

    const Function* At(uint32_t va) const {
        auto before = [](const Function& f, uint32_t v) { return f.va < v; };
        auto it = std::lower_bound(functions.begin(), functions.end(), va, before);
        return it != functions.end() && it->va == va ? &*it : nullptr;
    }

    uint32_t Word(uint32_t va) const { return x.U32(va); }
};

// Masks what relinking moves: branches, address halves

constexpr uint32_t kAddi = 14;
constexpr uint32_t kAddis = 15;

bool IsDForm(uint32_t op) { return op == 14 || op == 24 || (op >= 32 && op <= 55) || op == 58 || op == 62; }
bool IsDsForm(uint32_t op) { return op == 58 || op == 62; }
// addi and the integer loads
bool WritesRd(uint32_t op) { return op == 14 || (op >= 32 && op <= 35) || (op >= 40 && op <= 43) || op == 58; }
uint32_t Rd(uint32_t w) { return w >> 21 & 31; }
uint32_t Ra(uint32_t w) { return w >> 16 & 31; }

std::vector<uint32_t> Masked(const Image& img, const Function& f) {
    bool high[32] = {};
    std::vector<uint32_t> out;
    for (uint32_t va = f.va; va < f.End(); va += 4) {
        uint32_t w = img.Word(va);
        uint32_t op = w >> 26;
        if (op == kBranch) {
            uint32_t t = BranchTarget(va, w);
            if (t < f.va || t >= f.End()) w &= ~0x03FFFFFCu;
        } else if (op == kAddis) {
            high[Rd(w)] = true;
            w &= 0xFFFF0000;
        } else if (IsDForm(op) && Ra(w) && high[Ra(w)]) {
            w &= IsDsForm(op) ? 0xFFFF0003 : 0xFFFF0000;
        }
        if (WritesRd(op)) high[Rd(w)] = false;
        out.push_back(w);
    }
    return out;
}

uint64_t Hash(const std::vector<uint32_t>& words) {
    uint64_t h = 0xCBF29CE484222325ull;  // FNV-1a
    for (uint32_t w : words)
        for (int i = 0; i < 4; i++) h = (h ^ (w >> (24 - 8 * i) & 0xFF)) * 0x100000001B3ull;
    return h;
}

constexpr uint32_t kLibrarySpan = 0x40000;  // a library's functions lie closer together than this
constexpr uint32_t kEnoughWords = 16;       // a shorter function has little besides its callees to tell it by

// 0 for one not to compare
std::vector<uint32_t> Callees(const Image& img, const Function& f) {
    std::vector<uint32_t> out;
    for (uint32_t va = f.va; va < f.End(); va += 4) {
        uint32_t w = img.Word(va);
        if (w >> 26 != kBranch) continue;
        uint32_t t = BranchTarget(va, w);
        if ((t < f.va || t >= f.End()) && std::find(out.begin(), out.end(), t) == out.end()) out.push_back(t);
    }
    for (uint32_t& t : out) {
        uint32_t away = t > f.va ? t - f.va : f.va - t;
        if (!img.At(t) || (away >= kLibrarySpan && f.words >= kEnoughWords)) t = 0;
    }
    return out;
}

// Likeness: runs of instructions, without what moves

constexpr size_t kRun = 4;
constexpr size_t kMinRuns = 24;  // fewer in common says nothing
constexpr double kAlike = 0.6;   // share of common runs for a match

// lwz of a vtable slot, tells XAudio's wrappers apart
bool LoadsSlot(uint32_t w, uint32_t next) {
    constexpr uint32_t kLwz = 32;
    constexpr uint32_t kMtctr = 0x7C0903A6;
    return w >> 26 == kLwz && (next & 0xFC1FFFFF) == kMtctr;
}

// without registers, targets and offsets
uint32_t Shape(uint32_t w, uint32_t next) {
    uint32_t op = w >> 26;
    bool extended = op == 4 || op == 19 || op == 31 || op == 59 || op == 63;
    if (extended) return w & 0xFC0007FE;
    bool branch = op == kBranch || op == kBranchCond;
    bool offset = (op == kAddi && Ra(w)) || (op >= 32 && !LoadsSlot(w, next));
    return w & (branch || offset ? 0xFC000000 : 0xFC00FFFF);
}

// hashes of f's runs, sorted, each once
std::vector<uint16_t> Runs(const Image& img, const Function& f) {
    constexpr uint32_t kMix = 0x9E3779B1;  // 2^32 by the golden ratio
    std::vector<uint32_t> words = Masked(img, f);
    words.push_back(0);
    std::vector<uint16_t> out;
    for (size_t i = 0; i + kRun < words.size(); i++) {
        uint32_t hash = 0;
        for (size_t k = i; k < i + kRun; k++) {
            hash = (hash + Shape(words[k], words[k + 1])) * kMix;
            hash ^= hash >> 15;
        }
        out.push_back(uint16_t(hash >> 16));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

struct RunIndex {
    std::vector<std::vector<uint32_t>> holders{0x10000};  // functions with each run
    std::vector<size_t> sizes;                            // runs of each function
    explicit RunIndex(const Image& img) {
        for (const Function& f : img.functions) {
            std::vector<uint16_t> runs = Runs(img, f);
            for (uint16_t p : runs) holders[p].push_back(uint32_t(sizes.size()));
            sizes.push_back(runs.size());
        }
    }

    // share of runs in common
    void Score(const std::vector<uint16_t>& runs, std::vector<double>& scores) const {
        std::vector<uint32_t> both(sizes.size());
        for (uint16_t p : runs)
            for (uint32_t i : holders[p]) both[i]++;
        for (size_t i = 0; i < both.size(); i++) {
            if (both[i] < kMinRuns) continue;
            scores[i] = std::max(scores[i], double(both[i]) / double(runs.size() + sizes[i] - both[i]));
        }
    }
};

// Device field offsets, by the code around their uses

constexpr uint32_t kFarField = 0x400;  // the library's other structures are smaller
constexpr uint32_t kLastField = 0x7FFF;

bool IsFarField(const std::string& name, uint32_t offset) {
    return name.starts_with("Device_") && offset >= kFarField;
}

using Marks = std::map<uint32_t, std::set<uint32_t>>;  // the offsets used where each mark is

void AddMarks(const Image& img, const Function& f, Marks& marks) {
    constexpr size_t kAround = 4;  // instructions on either side
    constexpr uint32_t kOri = 24;
    std::vector<uint32_t> words = Masked(img, f);
    words.insert(words.begin(), kAround, 0);
    words.insert(words.end(), kAround + 1, 0);
    for (size_t i = kAround; i + kAround + 1 < words.size(); i++) {
        uint32_t op = words[i] >> 26;
        uint32_t offset = words[i] & (IsDsForm(op) ? 0xFFFC : 0xFFFF);
        if (!IsDForm(op) || op == kOri || !Ra(words[i]) || offset < kFarField || offset > kLastField) continue;
        std::vector<uint32_t> shapes;
        for (size_t k = i - kAround; k <= i + kAround; k++) shapes.push_back(Shape(words[k], words[k + 1]));
        marks[uint32_t(Hash(shapes))].insert(offset);
    }
}

// from the code around the named functions
Marks DeviceMarks(const Image& img, const std::map<std::string, uint32_t>& symbols) {
    constexpr uint32_t kMargin = 0x10000;  // about half the library
    uint32_t first = UINT32_MAX;
    uint32_t last = 0;
    for (auto& [name, va] : symbols) {
        if (!va || !name.starts_with("D3DDevice_")) continue;
        first = std::min(first, va);
        last = std::max(last, va);
    }
    Marks marks;
    for (const Function& f : img.functions)
        if (f.va + kMargin >= first && f.va <= last + kMargin) AddMarks(img, f, marks);
    return marks;
}


struct Sig {
    uint32_t len = 0;  // instructions, 0 for a callee not to compare
    uint64_t hash = 0;
    std::vector<Sig> calls;
    bool leaf = true;
    uint32_t count = 1;      // identical functions: the nth in address order
    uint32_t nth = 0;
    std::vector<uint16_t> runs;   // empty when fewer than kMinRuns
    bool twin = false;            // an unnamed function matches as well
};

Sig MakeSig(const Image& img, const Function& f, int depth) {
    Sig s;
    s.len = f.words;
    s.hash = img.HashOf(f);
    if (depth <= 0) return s;
    s.leaf = false;
    for (uint32_t c : Callees(img, f)) s.calls.push_back(c ? MakeSig(img, *img.At(c), depth - 1) : Sig{});
    return s;
}

bool CallsMatch(const Image& img, const Function& f, const Sig& s) {
    if (s.leaf) return true;
    std::vector<uint32_t> callees = Callees(img, f);
    if (callees.size() != s.calls.size()) return false;
    for (size_t i = 0; i < callees.size(); i++) {
        const Function* c = img.At(callees[i]);
        const Sig& k = s.calls[i];
        if (!k.len || (!c && f.words >= kEnoughWords)) continue;
        if (!c || c->words != k.len || img.HashOf(*c) != k.hash || !CallsMatch(img, *c, k)) return false;
    }
    return true;
}

// data address: the D form completing it in a named function
struct DataRef {
    std::string in;
    uint32_t insn = 0;
};

// one signature per library build (LTCG differs)
struct SigFile {
    std::map<std::string, std::vector<Sig>> symbols;
    std::map<std::string, DataRef> data;
    std::map<std::string, std::set<uint32_t>> marks;  // of the device's far fields
    std::map<std::string, uint32_t> layout;           // the build's layout.toml
    int build = 0;
};

void ReadCalls(const toml::array& a, Sig& s) {
    s.leaf = false;
    for (auto& e : a) {
        Sig k;
        if (auto c = e.as_array(); c && c->size() >= 2) {
            k.len = uint32_t(c->get(0)->value_or(int64_t(0)));
            k.hash = std::stoull(c->get(1)->value_or(std::string("0")), nullptr, 0);
            if (c->size() > 2 && c->get(2)->as_array()) ReadCalls(*c->get(2)->as_array(), k);
        }
        s.calls.push_back(k);
    }
}

Sig ReadSig(const toml::table& t) {
    Sig s;
    s.len = uint32_t(t["len"].value_or(int64_t(0)));
    s.hash = std::stoull(t["hash"].value_or(std::string("0")), nullptr, 0);
    s.count = uint32_t(t["count"].value_or(int64_t(1)));
    s.nth = uint32_t(t["nth"].value_or(int64_t(0)));
    if (auto a = t["calls"].as_array()) ReadCalls(*a, s);
    std::string runs = t["runs"].value_or(std::string());
    for (size_t i = 0; i + 4 <= runs.size(); i += 4)
        s.runs.push_back(uint16_t(std::stoul(runs.substr(i, 4), nullptr, 16)));
    s.twin = t["twin"].value_or(false);
    return s;
}

std::string WriteCalls(const Sig& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.calls.size(); i++) {
        const Sig& c = s.calls[i];
        if (i) r += ", ";
        if (!c.len) {
            r += "0";
            continue;
        }
        r += "[" + Hex(c.len) + ", \"" + Hex(c.hash) + "\"";
        if (!c.leaf) r += ", " + WriteCalls(c);
        r += "]";
    }
    return r + "]";
}

// four hex digits each
std::string WriteRuns(const std::vector<uint16_t>& runs) {
    std::string r;
    char b[8];
    for (uint16_t p : runs) {
        std::snprintf(b, sizeof b, "%04X", unsigned(p));
        r += b;
    }
    return r;
}

std::string WriteSig(const Sig& s) {
    std::string r = "{len = " + Hex(s.len) + ", hash = \"" + Hex(s.hash) + "\"";
    if (s.count > 1) r += ", count = " + std::to_string(s.count) + ", nth = " + std::to_string(s.nth);
    if (!s.calls.empty()) r += ", calls = " + WriteCalls(s);
    if (!s.runs.empty()) r += ", runs = \"" + WriteRuns(s.runs) + "\"";
    if (s.twin) r += ", twin = true";
    return r + "}";
}

std::optional<toml::table> ParseToml(const fs::path& p) {
    try {
        return toml::parse_file(p.string());
    } catch (const toml::parse_error& e) {
        std::fprintf(stderr, "%s: %s\n", p.string().c_str(), std::string(e.description()).c_str());
        return std::nullopt;
    }
}

// eight hex digits each
std::string WriteMarks(const std::set<uint32_t>& marks) {
    std::string r;
    char b[12];
    for (uint32_t m : marks) {
        std::snprintf(b, sizeof b, "%08X", unsigned(m));
        r += b;
    }
    return r;
}

std::set<uint32_t> ReadMarks(const std::string& text) {
    std::set<uint32_t> marks;
    for (size_t i = 0; i + 8 <= text.size(); i += 8) marks.insert(uint32_t(std::stoul(text.substr(i, 8), nullptr, 16)));
    return marks;
}

bool LoadLayout(const fs::path& p, std::map<std::string, uint32_t>& layout) {
    std::optional<toml::table> parsed = ParseToml(p);
    if (!parsed) return false;
    if (auto s = (*parsed)["layout"].as_table())
        for (auto& [k, v] : *s) layout[std::string(k.str())] = uint32_t(v.value_or(int64_t(0)));
    return true;
}

bool LoadSigs(const fs::path& p, SigFile& f) {
    std::optional<toml::table> parsed = ParseToml(p);
    if (!parsed) return false;
    if (auto s = (*parsed)["symbols"].as_table())
        for (auto& [k, v] : *s) {
            std::vector<Sig>& sigs = f.symbols[std::string(k.str())];
            if (auto t = v.as_table()) sigs.push_back(ReadSig(*t));
            if (auto list = v.as_array())
                for (auto& e : *list)
                    if (auto t = e.as_table()) sigs.push_back(ReadSig(*t));
        }
    if (auto s = (*parsed)["data"].as_table())
        for (auto& [k, v] : *s) {
            DataRef d;
            if (auto e = v.as_table()) {
                d.in = (*e)["in"].value_or(std::string());
                d.insn = uint32_t((*e)["insn"].value_or(int64_t(0)));
            }
            f.data[std::string(k.str())] = d;
        }
    if (auto s = (*parsed)["marks"].as_table())
        for (auto& [k, v] : *s) f.marks[std::string(k.str())] = ReadMarks(v.value_or(std::string()));
    return true;
}

// 0 if none
uint32_t AddressAt(const Image& img, const Function& f, uint32_t va) {
    uint32_t w = img.Word(va);
    uint32_t base = Ra(w);
    if (!IsDForm(w >> 26) || !base) return 0;
    for (uint32_t p = va; p > f.va;) {
        p -= 4;
        uint32_t h = img.Word(p);
        if (h >> 26 != kAddis || Rd(h) != base || Ra(h)) continue;
        int32_t low = Sext(w & (IsDsForm(w >> 26) ? 0xFFFC : 0xFFFF), 16);
        return (h << 16) + uint32_t(low);
    }
    return 0;
}

// Sign mode: from hand-named configs

struct Config {
    fs::path root;
    std::string xex;
    std::map<std::string, uint32_t> symbols;
    std::map<std::string, uint32_t> data;
    std::map<std::string, uint32_t> layout;
    bool xdk = false;  // its layout comes from the SDK
};

bool LoadConfig(const fs::path& p, Config& cfg) {
    std::optional<toml::table> parsed = ParseToml(p);
    if (!parsed) return false;
    toml::table& t = *parsed;
    if (auto a = t["includes"].as_array())
        for (auto& i : *a)
            if (auto s = i.value<std::string>(); s && !LoadConfig(p.parent_path() / *s, cfg)) return false;
    if (auto v = t["xex"]["path"].value<std::string>()) cfg.xex = *v;
    if (t["xex"]["xdk"]) cfg.xdk = true;
    for (auto [key, out] : {std::pair{"symbols", &cfg.symbols}, {"data", &cfg.data}, {"layout", &cfg.layout}})
        if (auto s = t[key].as_table())
            for (auto& [k, v] : *s) (*out)[std::string(k.str())] = uint32_t(v.value_or(int64_t(0)));
    return true;
}

// identical functions keep their address order
void Rank(const Image& img, Sig& s, uint32_t va) {
    s.count = 0;
    for (const Function& f : img.functions) {
        if (f.words != s.len || img.HashOf(f) != s.hash || !CallsMatch(img, f, s)) continue;
        if (f.va == va) s.nth = s.count;
        s.count++;
    }
}

bool HasTwin(const Image& img, const RunIndex& index, const Sig& s, const std::set<uint32_t>& named) {
    std::vector<double> scores(img.functions.size());
    index.Score(s.runs, scores);
    for (size_t i = 0; i < scores.size(); i++)
        if (scores[i] >= kAlike && !named.count(img.functions[i].va)) return true;
    return false;
}

constexpr int kCallDepth = 2;

void SignFunctions(const Image& img, const Config& cfg, SigFile& sf, std::map<std::string, uint32_t>& at) {
    RunIndex index(img);
    std::set<uint32_t> named;
    for (auto& [name, va] : cfg.symbols) named.insert(va);
    for (auto& [name, va] : cfg.symbols) {
        // titles replace it, the default has the same bytes
        if (!va || name == "XMemFree") continue;
        const Function* f = img.At(va);
        if (!f) {
            std::fprintf(stderr, "  %s at %s is no function start\n", name.c_str(), Hex(va).c_str());
            continue;
        }
        Sig s = MakeSig(img, *f, kCallDepth);
        Rank(img, s, va);
        s.runs = Runs(img, *f);
        if (s.runs.size() < kMinRuns) s.runs.clear();
        s.twin = HasTwin(img, index, s, named);
        at[name] = va;
        std::vector<Sig>& sigs = sf.symbols[name];
        std::string text = WriteSig(s);
        auto same = [&](const Sig& o) { return WriteSig(o) == text; };
        if (std::none_of(sigs.begin(), sigs.end(), same)) sigs.push_back(s);
    }
}

void SignData(const Image& img, const Config& cfg, SigFile& sf, const std::map<std::string, uint32_t>& at) {
    for (auto& [name, dva] : cfg.data) {
        if (!dva || sf.data.count(name)) continue;
        for (auto& [fn, va] : at) {
            const Function& f = *img.At(va);
            for (uint32_t p = f.va; p < f.End() && !sf.data.count(name); p += 4)
                if (AddressAt(img, f, p) == dva) sf.data[name] = {fn, (p - f.va) / 4};
            if (sf.data.count(name)) break;
        }
        if (sf.data.count(name)) continue;
        std::fprintf(stderr, "  data %s: no signed function forms its address\n", name.c_str());
    }
}

// a few marks for each far field, only ones no other field shares
void SignLayout(const Image& img, const Config& cfg, SigFile& sf) {
    constexpr size_t kEnoughMarks = 12;
    Marks here = DeviceMarks(img, cfg.symbols);
    for (auto& [name, offset] : cfg.layout) {
        if (!IsFarField(name, offset)) continue;
        std::set<uint32_t> marks = sf.marks[name];
        for (auto& [mark, offsets] : here)
            if (marks.size() < kEnoughMarks && offsets == std::set{offset}) marks.insert(mark);
        if (marks.empty()) sf.marks.erase(name);
        else sf.marks[name] = marks;
    }
}

bool SignTitle(const fs::path& cp, SigFile& sf) {
    Config cfg;
    cfg.layout = sf.layout;
    if (!LoadConfig(cp, cfg)) return false;
    fs::path root = cp.parent_path().parent_path();
    Image img;
    if (!img.Load(root / cfg.xex)) return false;
    std::map<std::string, uint32_t> at;
    SignFunctions(img, cfg, sf, at);
    SignData(img, cfg, sf, at);
    SignLayout(img, cfg, sf);
    std::fprintf(stderr, "%s: %zu functions, %zu data signed\n", cp.filename().string().c_str(), at.size(),
                 cfg.data.size());
    return true;
}

std::string SigFileText(const SigFile& sf) {
    std::string s = "# XDK functions and data found by their bytes, written by xex_symbols --sign\n\n[symbols]\n";
    for (auto& [k, sigs] : sf.symbols) {
        if (sigs.size() == 1) {
            s += k + " = " + WriteSig(sigs[0]) + "\n";
            continue;
        }
        s += k + " = [";
        for (size_t i = 0; i < sigs.size(); i++) s += (i ? ", " : "") + WriteSig(sigs[i]);
        s += "]\n";
    }
    s += "\n[data]\n";
    for (auto& [k, d] : sf.data) s += k + " = {in = \"" + d.in + "\", insn = " + std::to_string(d.insn) + "}\n";
    s += "\n[marks]\n";
    for (auto& [k, marks] : sf.marks) s += k + " = \"" + WriteMarks(marks) + "\"\n";
    return s;
}

// add: keeps out's signatures and adds differing ones
int Sign(const fs::path& out, const std::vector<fs::path>& configs, bool add) {
    SigFile sf;
    if (add && fs::exists(out) && !LoadSigs(out, sf)) return 1;
    fs::path layout = out.parent_path() / "layout.toml";
    if (fs::exists(layout) && !LoadLayout(layout, sf.layout)) return 1;
    for (auto& cp : configs)
        if (!SignTitle(cp, sf)) return 1;
    std::ofstream(out, std::ios::binary) << SigFileText(sf);
    return 0;
}

// Scan mode

void PrintLibraries(const fs::path& path, const xex::Image& x) {
    std::fprintf(stderr, "%s: title %08X\n  libraries:", path.filename().string().c_str(), x.title_id);
    for (auto& l : x.libraries) std::fprintf(stderr, " %s %u.%u.%u", l.name.c_str(), l.major, l.minor, l.build);
    std::fprintf(stderr, "\n");
}

// D3D9 or XAPILIB build picks the signature set first
std::vector<uint16_t> WantedBuilds(const xex::Image& x) {
    std::vector<uint16_t> want;
    for (const char* pick : {"D3D9", "D3D9LTCG", "XAPILIB"})
        for (auto& l : x.libraries)
            if (l.name == pick) want.push_back(l.build);
    for (auto& l : x.libraries) want.push_back(l.build);
    return want;
}

// empty after listing the available ones
fs::path SignatureDir(const xex::Image& x, const fs::path& xdk, uint16_t& build) {
    for (auto b : WantedBuilds(x)) {
        if (!fs::exists(xdk / std::to_string(b) / "signatures.toml")) continue;
        build = b;
        return xdk / std::to_string(b);
    }
    std::fprintf(stderr, "  no signatures for these library builds; available:");
    std::error_code ec;
    for (auto& e : fs::directory_iterator(xdk, ec))
        if (fs::exists(e.path() / "signatures.toml")) std::fprintf(stderr, " %s", e.path().filename().string().c_str());
    std::fprintf(stderr, "\n");
    return {};
}

using HashIndex = std::map<std::pair<uint32_t, uint64_t>, std::vector<uint32_t>>;

std::vector<uint32_t> Hits(const Image& img, const HashIndex& by_hash, const Sig& s) {
    std::vector<uint32_t> hits;
    auto it = by_hash.find({s.len, s.hash});
    if (it != by_hash.end())
        for (uint32_t va : it->second)
            if (CallsMatch(img, *img.At(va), s)) hits.push_back(va);
    return hits;
}

// one address found for several names: none of them is certain
void DropSharedClaims(std::map<std::string, uint32_t>& found, std::vector<std::string>& report) {
    std::map<uint32_t, std::vector<std::string>> claims;
    for (auto& [name, va] : found) claims[va].push_back(name);
    for (auto& [va, names] : claims) {
        if (names.size() < 2) continue;
        std::string line = "  " + Hex(va) + " claimed by";
        for (auto& name : names) {
            line += " " + name;
            found.erase(name);
        }
        report.push_back(line + ", dropped all");
    }
}

// the nth of identical ones, or a single hit
std::map<std::string, uint32_t> FindSymbols(const Image& img, const SigFile& sf, std::vector<std::string>& report) {
    HashIndex by_hash;
    for (const Function& f : img.functions) by_hash[{f.words, img.HashOf(f)}].push_back(f.va);
    std::map<std::string, uint32_t> found;
    for (auto& [name, sigs] : sf.symbols) {
        std::vector<uint32_t> unsure;
        for (const Sig& s : sigs) {
            std::vector<uint32_t> hits = Hits(img, by_hash, s);
            if (hits.size() == s.count && s.nth < hits.size()) {
                found[name] = hits[s.nth];
                break;
            }
            if (unsure.empty()) unsure = hits;
        }
        if (found.count(name) || unsure.empty()) continue;
        std::string line = "  ambiguous " + name + ":";
        for (uint32_t a : unsure) line += " " + Hex(a);
        report.push_back(line);
    }
    DropSharedClaims(found, report);
    return found;
}

std::vector<SigFile> OtherSets(const fs::path& xdk, const fs::path& own) {
    std::vector<SigFile> sets;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(xdk, ec)) {
        fs::path file = e.path() / "signatures.toml";
        SigFile sf;
        sf.build = std::atoi(e.path().filename().string().c_str());
        if (e.path() == own || !fs::exists(file) || !LoadSigs(file, sf)) continue;
        if (LoadLayout(e.path() / "layout.toml", sf.layout)) sets.push_back(sf);
    }
    std::sort(sets.begin(), sets.end(), [](auto& a, auto& b) { return a.build < b.build; });
    return sets;
}

// names whose sets agree on a free address
void FindByOtherBuilds(const Image& img, const std::vector<SigFile>& others, std::map<std::string, uint32_t>& found,
                       std::vector<std::string>& report) {
    std::map<std::string, std::set<uint32_t>> places;
    for (const SigFile& sf : others) {
        std::vector<std::string> unused;
        for (auto& [name, va] : FindSymbols(img, sf, unused))
            if (!found.count(name)) places[name].insert(va);
    }
    std::set<uint32_t> taken;
    for (auto& [name, va] : found) taken.insert(va);
    std::map<std::string, uint32_t> fresh;
    for (auto& [name, vas] : places)
        if (vas.size() == 1 && !taken.count(*vas.begin())) fresh[name] = *vas.begin();
    DropSharedClaims(fresh, report);
    if (fresh.empty()) return;
    std::string line = "  " + std::to_string(fresh.size()) + " found by other builds' signatures:";
    for (auto& [name, va] : fresh) line += " " + name;
    report.push_back(line);
    found.merge(fresh);
}

// best and runner up score, and whose the best is
struct Best {
    double score = 0;
    double next = 0;
    size_t who = 0;
    void Add(double v, size_t w) {
        if (v > score) {
            next = score;
            score = v;
            who = w;
        } else {
            next = std::max(next, v);
        }
    }
    double Lead() const { return score - next; }
};

std::map<std::string, std::vector<const Sig*>> SigsByName(const std::vector<SigFile>& sets) {
    std::map<std::string, std::vector<const Sig*>> known;
    for (const SigFile& sf : sets)
        for (auto& [name, sigs] : sf.symbols)
            for (const Sig& s : sigs) known[name].push_back(&s);
    return known;
}

struct Guess {
    std::string name;
    Best best;
    bool sure;
};

// best function per name and best name per function
std::vector<Guess> GuessByRuns(const Image& img, const std::vector<SigFile>& sets, const std::set<uint32_t>& taken,
                               std::vector<Best>& by_function) {
    RunIndex index(img);
    std::vector<Guess> guesses;
    for (auto& [name, sigs] : SigsByName(sets)) {
        // the other build's is only a short wrapper
        auto unsure = [](const Sig* s) { return s->runs.empty() || s->twin; };
        std::vector<double> scores(img.functions.size());
        for (const Sig* s : sigs) index.Score(s->runs, scores);
        Best best;
        for (size_t i = 0; i < scores.size(); i++) {
            if (taken.count(img.functions[i].va)) continue;
            best.Add(scores[i], i);
            by_function[i].Add(scores[i], guesses.size());
        }
        guesses.push_back({name, best, std::none_of(sigs.begin(), sigs.end(), unsure)});
    }
    return guesses;
}

// by likeness; uncertain ones are only reported
void FindByRuns(const Image& img, const std::vector<SigFile>& sets, std::map<std::string, uint32_t>& found,
                std::vector<std::string>& report) {
    constexpr double kLead = 0.15;
    constexpr double kMaybe = 0.4;
    std::set<uint32_t> taken;
    for (auto& [name, va] : found) taken.insert(va);
    std::vector<Best> by_function(img.functions.size());
    std::vector<Guess> guesses = GuessByRuns(img, sets, taken, by_function);
    for (size_t i = 0; i < guesses.size(); i++) {
        auto& [name, best, sure] = guesses[i];
        if (found.count(name) || best.score < kMaybe || best.Lead() < kLead) continue;
        const Best& rival = by_function[best.who];
        if (rival.who != i || rival.Lead() < kLead) continue;
        uint32_t va = img.functions[best.who].va;
        char score[16];
        std::snprintf(score, sizeof score, "%.2f", best.score);
        if (sure && best.score >= kAlike) {
            found[name] = va;
            report.push_back("  " + name + " found by likeness (" + score + ") at " + Hex(va));
        } else {
            report.push_back("  maybe " + name + " (" + score + ") at " + Hex(va) + ", check it by hand");
        }
    }
}

std::map<std::string, uint32_t> FindData(const Image& img, const SigFile& sf,
                                         const std::map<std::string, uint32_t>& found) {
    std::map<std::string, uint32_t> data;
    for (auto& [name, d] : sf.data) {
        auto it = found.find(d.in);
        const Function* f = it == found.end() ? nullptr : img.At(it->second);
        data[name] = f && d.insn < f->words ? AddressAt(img, *f, f->va + d.insn * 4) : 0;
    }
    return data;
}

// Layout of a build the SDK has none for

// 0 when only one mark or a close second
uint32_t Agreed(const std::map<uint32_t, uint32_t>& votes) {
    uint32_t best = 0;
    uint32_t most = 0;
    uint32_t next = 0;
    for (auto& [offset, count] : votes) {
        next = std::max(next, std::min(count, most));
        if (count <= most) continue;
        most = count;
        best = offset;
    }
    return most >= 2 && most > 2 * next ? best : 0;
}

std::map<std::string, uint32_t> FarFields(const Marks& here, const std::vector<SigFile>& sets) {
    std::map<std::string, std::set<uint32_t>> known;
    for (const SigFile& sf : sets)
        for (auto& [name, marks] : sf.marks) known[name].insert(marks.begin(), marks.end());
    std::map<std::string, uint32_t> fields;
    for (auto& [name, marks] : known) {
        std::map<uint32_t, uint32_t> votes;
        for (uint32_t mark : marks) {
            auto it = here.find(mark);
            if (it != here.end() && it->second.size() == 1) votes[*it->second.begin()]++;
        }
        if (uint32_t offset = Agreed(votes)) fields[name] = offset;
    }
    return fields;
}

// sets.size() without one
size_t MostAlike(const Marks& here, const std::vector<SigFile>& sets) {
    size_t alike = sets.size();
    double best = 0;
    for (size_t i = 0; i < sets.size(); i++) {
        size_t all = 0;
        size_t both = 0;
        for (auto& [name, marks] : sets[i].marks) {
            all += marks.size();
            for (uint32_t mark : marks) both += here.count(mark);
        }
        double share = all ? double(both) / double(all) : 0;
        if (share <= best) continue;
        best = share;
        alike = i;
    }
    return alike;
}

// 0 when its neighbours moved apart
uint32_t Between(uint32_t offset, const std::map<uint32_t, uint32_t>& moved) {
    auto after = moved.upper_bound(offset);
    if (after == moved.begin() || after == moved.end()) return 0;
    auto before = std::prev(after);
    uint32_t by = after->second - after->first;
    return before->second - before->first == by ? offset + by : 0;
}

// the neighbouring builds differ or lack it
bool Varies(const std::vector<SigFile>& sets, size_t at, const std::string& key) {
    uint32_t value = sets[at].layout.at(key);
    for (size_t i : {at - 1, at + 1}) {
        if (i >= sets.size()) continue;
        auto it = sets[i].layout.find(key);
        if (it == sets[i].layout.end() || it->second != value) return true;
    }
    return false;
}

// a key of XAudio 1 or XAudio2, when the title links the other one
bool OtherXAudio(const xex::Image& x, const std::string& key) {
    auto second = [](auto& l) { return l.name.starts_with("XAUDIO2"); };
    bool two = std::any_of(x.libraries.begin(), x.libraries.end(), second);
    return key.starts_with("XAudio") && key.starts_with("XAudio2") != two;
}

struct NewLayout {
    int like = 0;  // the build it is made from, 0 when none is alike
    std::map<std::string, uint32_t> keys;
    std::set<std::string> check;  // taken over, though the builds don't agree
    std::string missing;
    size_t found = 0;   // by their marks
    size_t placed = 0;  // between those
};

NewLayout MakeLayout(const Image& img, const std::vector<SigFile>& sets, const std::map<std::string, uint32_t>& named) {
    NewLayout out;
    Marks here = DeviceMarks(img, named);
    size_t at = MostAlike(here, sets);
    if (at == sets.size()) return out;
    out.like = sets[at].build;
    std::map<std::string, uint32_t> far = FarFields(here, sets);
    std::map<uint32_t, uint32_t> moved;  // offsets in the like build to the ones here
    for (auto& [name, offset] : sets[at].layout)
        if (far.count(name)) moved[offset] = far[name];
    for (auto& [name, offset] : sets[at].layout) {
        if (OtherXAudio(img.x, name)) continue;
        if (!IsFarField(name, offset)) {
            out.keys[name] = offset;
            if (Varies(sets, at, name)) out.check.insert(name);
        } else if (far.count(name)) {
            out.keys[name] = far[name];
            out.found++;
        } else if (uint32_t place = Between(offset, moved)) {
            out.keys[name] = place;
            out.placed++;
        } else {
            out.missing += " " + name;
        }
    }
    return out;
}

void PrintLayout(const NewLayout& layout) {
    if (!layout.like) {
        std::fprintf(stderr, "  no layout for this build, and none of the SDK's is like it\n");
        return;
    }
    size_t same = layout.keys.size() - layout.found - layout.placed;
    std::fprintf(stderr, "  layout made from %d's: %zu fields found, %zu placed between them, %zu taken over\n",
                 layout.like, layout.found, layout.placed, same);
    std::string check;
    for (auto& name : layout.check) check += " " + name;
    if (!check.empty()) std::fprintf(stderr, "  check these by hand, builds differ:%s\n", check.c_str());
    if (layout.missing.empty()) return;
    std::fprintf(stderr, "  not found, the game stops at the ones it needs:%s\n", layout.missing.c_str());
}

constexpr const char* kCheck = "  # check, builds differ";

std::string LayoutValue(uint32_t value, bool check) {
    return (value ? Hex(value) : "0") + (check ? kCheck : "");
}

// Adds what the config lacks, other lines stay

constexpr const char* kNotFound = "0  # not found";  // a 0 of the scan's own, which a later scan may fill in

struct ConfigFile {
    std::vector<std::string> lines;
    std::string line_end = "\n";

    explicit ConfigFile(const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        for (std::string line; std::getline(f, line);) {
            if (line.ends_with('\r')) {
                line.pop_back();
                line_end = "\r\n";
            }
            lines.push_back(line);
        }
    }

    bool Save(const fs::path& p) const {
        std::ofstream f(p, std::ios::binary);
        for (auto& line : lines) f << line << line_end;
        return bool(f.flush());
    }

    size_t Header(const std::string& section) const {
        size_t i = 0;
        while (i < lines.size() && !lines[i].starts_with("[" + section + "]")) i++;
        return i;
    }

    size_t End(size_t header) const {
        size_t i = header + 1;
        while (i < lines.size() && !lines[i].starts_with('[')) i++;
        return i;
    }

    std::string* Find(const std::string& section, const std::string& key) {
        size_t header = Header(section);
        size_t end = End(header);
        for (size_t i = header + 1; i < end; i++)
            if (lines[i].substr(0, lines[i].find_first_of(" =")) == key) return &lines[i];
        return nullptr;
    }

    void Set(const std::string& section, const std::string& key, const std::string& value) {
        if (std::string* line = Find(section, key)) {
            *line = line->substr(0, line->find('=') + 1) + " " + value;
            return;
        }
        size_t header = Header(section);
        if (header == lines.size()) lines.insert(lines.end(), {"", "[" + section + "]"});
        header = Header(section);
        // after the last entry, its = in the same column
        size_t at = header + 1;
        size_t column = 0;
        for (size_t i = at; i < End(header); i++) {
            size_t equals = lines[i].find('=');
            if (equals == std::string::npos || lines[i].starts_with('#')) continue;
            at = i + 1;
            column = equals;
        }
        std::string name = key;
        if (name.size() + 1 < column) name.resize(column - 1, ' ');
        lines.insert(lines.begin() + std::ptrdiff_t(at), name + " = " + value);
    }
};

std::vector<std::string> AddNames(ConfigFile& file, const std::string& section,
                                  const std::map<std::string, uint32_t>& have,
                                  const std::map<std::string, uint32_t>& scan) {
    std::vector<std::string> added;
    for (auto& [name, va] : scan) {
        if (!va) continue;
        auto own = have.find(name);
        std::string* line = file.Find(section, name);
        if (own != have.end() && !(line && line->ends_with(kNotFound))) {
            if (own->second && own->second != va)
                std::fprintf(stderr, "  kept %s = %s, the scan finds %s\n", name.c_str(), Hex(own->second).c_str(),
                             Hex(va).c_str());
            continue;
        }
        auto other = std::find_if(have.begin(), have.end(), [va = va](auto& h) { return h.second == va; });
        if (other != have.end()) {
            std::fprintf(stderr, "  not added: %s is at %s, which the config names %s\n", name.c_str(),
                         Hex(va).c_str(), other->first.c_str());
            continue;
        }
        file.Set(section, name, Hex(va));
        std::fprintf(stderr, "  added %s = %s\n", name.c_str(), Hex(va).c_str());
        added.push_back(name);
    }
    return added;
}

// the layout only for an XDK build the SDK does not have
int AddToConfig(const fs::path& path, uint16_t build, const std::map<std::string, uint32_t>& symbols,
                const std::map<std::string, uint32_t>& data, const NewLayout& layout) {
    Config cfg;
    if (!LoadConfig(path, cfg)) return 1;
    ConfigFile file(path);
    size_t added = AddNames(file, "symbols", cfg.symbols, symbols).size();
    added += AddNames(file, "data", cfg.data, data).size();
    size_t fields = 0;
    if (!cfg.xdk && build) {
        file.Set("xex", "xdk", std::to_string(build));
        // guesses nobody confirmed give way to the SDK's layout
        std::erase_if(file.lines, [](auto& line) { return line.ends_with(kCheck); });
        std::fprintf(stderr, "  added xdk = %u\n", build);
    } else if (!cfg.xdk) {
        for (auto& [name, value] : layout.keys) {
            if (cfg.layout.count(name)) continue;
            file.Set("layout", name, LayoutValue(value, layout.check.count(name)));
            fields++;
        }
    }
    if (fields) PrintLayout(layout);
    std::fprintf(stderr, "  %zu names and %zu layout fields added to %s\n", added, fields, path.string().c_str());
    bool changed = added || fields || (!cfg.xdk && build);
    return !changed || file.Save(path) ? 0 : 1;
}

std::string Table(const std::map<std::string, uint32_t>& m, const std::set<std::string>* check = nullptr) {
    std::vector<std::string> keys;
    size_t w = 0;
    for (auto& [k, v] : m) {
        keys.push_back(k);
        w = std::max(w, k.size());
    }
    std::sort(keys.begin(), keys.end(), [](auto& a, auto& b) { return Lower(a) < Lower(b); });
    std::string s;
    for (auto& k : keys) {
        uint32_t v = m.at(k);
        std::string value = check ? LayoutValue(v, check->count(k)) : v ? Hex(v) : kNotFound;
        s += k + std::string(w - k.size() + 1, ' ') + "= " + value + "\n";
    }
    return s;
}

// doubled from 8 until ~25000 instructions per partition
uint32_t Partitions(const Image& img) {
    constexpr uint32_t kFirstParts = 8;
    constexpr uint32_t kMaxParts = 256;
    constexpr uint64_t kPartWords = 25000;
    uint64_t words = 0;
    for (const Function& f : img.functions)
        if (!f.leaf) words += f.words;
    uint32_t parts = kFirstParts;
    while (parts < kMaxParts && words / kPartWords > parts * 3 / 2) parts *= 2;
    return parts;
}

void PrintScan(const std::map<std::string, uint32_t>& symbols, const std::map<std::string, uint32_t>& data,
               const std::vector<std::string>& report) {
    std::string miss;
    size_t functions_found = 0;
    size_t data_found = 0;
    for (auto& [k, va] : symbols) {
        functions_found += va != 0;
        if (!va) miss += " " + k;
    }
    for (auto& [k, va] : data) {
        data_found += va != 0;
        if (!va) miss += " " + k;
    }
    std::fprintf(stderr, "  found %zu of %zu functions, %zu of %zu data\n", functions_found, symbols.size(),
                 data_found, data.size());
    for (auto& r : report) std::fprintf(stderr, "%s\n", r.c_str());
    if (!miss.empty()) std::fprintf(stderr, "  missing (0, the host traps if the game calls one):%s\n", miss.c_str());
}

// The game's name, from the XDBF resource the console lists it by

constexpr uint32_t kXdbfMagic = 0x58444246;  // "XDBF"
constexpr uint32_t kXdbfHeader = 24;
constexpr uint32_t kXdbfEntry = 18;
constexpr uint32_t kXdbfFreeEntry = 8;
constexpr uint32_t kStringTables = 3;  // the namespace whose entries are string tables, one per language
constexpr uint32_t kEnglish = 1;
constexpr uint32_t kStringMagic = 0x58535452;  // "XSTR"
constexpr uint32_t kStringHeader = 14;
constexpr uint32_t kTitleString = 0x8000;

uint32_t U16(const xex::Image& x, uint32_t va) {
    const uint8_t* p = x.Ptr(va);
    return uint32_t(p[0]) << 8 | p[1];
}

// the title in one language's string table, empty without one
std::string TitleString(const xex::Image& x, uint32_t table) {
    if (!x.Contains(table, kStringHeader) || x.U32(table) != kStringMagic) return {};
    uint32_t count = U16(x, table + 12);
    uint32_t p = table + kStringHeader;
    for (uint32_t i = 0; i < count && x.Contains(p, 4); i++) {
        uint32_t id = U16(x, p);
        uint32_t length = U16(x, p + 2);
        p += 4;
        if (id == kTitleString && x.Contains(p, length))
            return std::string(reinterpret_cast<const char*>(x.Ptr(p)), length);
        p += length;
    }
    return {};
}

// the English title, else the first language's
std::string ResourceTitle(const xex::Image& x) {
    std::string first;
    for (auto& r : x.resources) {
        if (!x.Contains(r.va, kXdbfHeader) || x.U32(r.va) != kXdbfMagic) continue;
        uint32_t entries = r.va + kXdbfHeader;
        uint32_t count = x.U32(r.va + 12);
        uint32_t data = entries + x.U32(r.va + 8) * kXdbfEntry + x.U32(r.va + 16) * kXdbfFreeEntry;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t entry = entries + i * kXdbfEntry;
            if (!x.Contains(entry, kXdbfEntry)) break;
            if (U16(x, entry) != kStringTables) continue;
            std::string title = TitleString(x, data + x.U32(entry + 10));
            if (x.U32(entry + 6) == kEnglish && !title.empty()) return title;
            if (first.empty()) first = title;
        }
    }
    return first;
}

// no trademark signs, single spaces, nothing to escape
std::string CleanTitle(std::string s) {
    for (std::string mark : {"\u2122", "\u00AE", "\u00A9", "(TM)", "(R)", "(C)"})
        for (size_t p = s.find(mark); p != std::string::npos; p = s.find(mark)) s.erase(p, mark.size());
    std::string title;
    for (char c : s) {
        if (uint8_t(c) < ' ') c = ' ';
        if (c == '"') c = '\'';
        bool extra_space = c == ' ' && (title.empty() || title.back() == ' ');
        if (c != '\\' && !extra_space) title += c;
    }
    if (title.ends_with(' ')) title.pop_back();
    return title.empty() ? "Game" : title;
}

// letters and digits only
std::string ExeName(const std::string& title) {
    std::string exe;
    for (char c : title)
        if (std::isalnum(uint8_t(c))) exe += c;
    return exe.empty() ? "Game" : exe;
}

// Scan output

struct ScanArgs {
    fs::path xex;
    fs::path xdk;
    fs::path out;
    std::string name;
    std::string library;
    std::string title;
};

std::string XexTable(const ScanArgs& args, const Image& img, uint16_t build) {
    std::string s = "# Recompiler input for " + args.xex.filename().string() + ", written by xex_symbols\n\n[xex]\n";
    // the xex's folder, so two games keep their own
    std::string folder = args.xex.parent_path().filename().string();
    s += "path = \"" + (folder.empty() ? "assets" : folder) + "/" + args.xex.filename().string() + "\"\n";
    s += "title = " + Hex(img.x.title_id) + "\nentry = " + Hex(img.x.entry) + "\n";
    if (build) s += "xdk = " + std::to_string(build) + "\n";
    s += "out = \"generated/" + args.name + "\"\n";
    s += "partitions = " + std::to_string(Partitions(img)) + "\n";
    s += "title_name = \"" + args.title + "\"  # shown in the window and message boxes\n";
    s += "library = \"" + args.library + "\"  # <exe>.dll, which the executable delay loads\n";
    return s;
}

int Scan(ScanArgs args) {
    Image img;
    if (!img.Load(args.xex)) return 1;
    PrintLibraries(args.xex, img.x);
    // a config without [symbols] is the template's placeholder
    bool written = false;
    if (fs::exists(args.out)) {
        std::optional<toml::table> config = ParseToml(args.out);
        if (!config) return 1;
        written = config->contains("symbols");
        if (written && (*config)["xex"]["entry"].value_or(int64_t(img.x.entry)) != int64_t(img.x.entry)) {
            std::fprintf(stderr, "  %s was written for another xex\n", args.out.string().c_str());
            return 1;
        }
    }
    args.title = CleanTitle(ResourceTitle(img.x));
    if (args.library.empty()) args.library = ExeName(args.title) + ".dll";
    std::fprintf(stderr, "  named %s, %s\n", args.title.c_str(), args.library.c_str());
    uint16_t build = 0;
    fs::path dir = SignatureDir(img.x, args.xdk, build);
    SigFile sf;
    if (!dir.empty() && !LoadSigs(dir / "signatures.toml", sf)) return 1;
    if (!dir.empty()) std::fprintf(stderr, "  using %s\n", dir.string().c_str());
    std::vector<std::string> report;
    std::map<std::string, uint32_t> found = FindSymbols(img, sf, report);
    std::vector<SigFile> sets = OtherSets(args.xdk, dir);
    FindByOtherBuilds(img, sets, found, report);
    std::map<std::string, uint32_t> data = FindData(img, sf, found);
    if (build) sets.push_back(sf);
    FindByRuns(img, sets, found, report);
    std::map<std::string, uint32_t> symbols = found;
    for (auto& [k, s] : sf.symbols) symbols.try_emplace(k, 0);
    // this build's set may lack a name the title links
    for (auto& set : sets)
        for (auto& [k, s] : set.symbols)
            if (!OtherXAudio(img.x, k)) symbols.try_emplace(k, 0);
    NewLayout layout;
    if (!build) layout = MakeLayout(img, sets, found);
    if (written) {
        for (auto& r : report) std::fprintf(stderr, "%s\n", r.c_str());
        return AddToConfig(args.out, build, symbols, data, layout);
    }
    PrintScan(symbols, data, report);
    if (!build) PrintLayout(layout);
    std::string s = XexTable(args, img, build);
    s += "\n# extra entry points\n[functions]\n";
    s += "\n# functions the host replaces or calls by name, 0 where the image has none\n[symbols]\n" + Table(symbols);
    s += "\n[data]\n" + Table(data);
    if (layout.like)
        s += "\n# the SDK has no layout for this XDK build, this one is made from " + std::to_string(layout.like) +
             "'s\n[layout]\n" + Table(layout.keys, &layout.check);
    if (args.out.empty()) std::fwrite(s.data(), 1, s.size(), stdout);
    else std::ofstream(args.out, std::ios::binary) << s;
    return 0;
}

// for xex2pe.py: base and entry little endian, then memory
int WriteImage(const fs::path& xex, const fs::path& update, const fs::path& out) {
    Image img;
    if (!img.Load(xex, update)) return 1;
    std::ofstream f(out, std::ios::binary);
    for (uint32_t v : {img.x.base, img.x.entry})
        for (int i = 0; i < 4; i++) f.put(char(v >> (8 * i)));
    f.write(reinterpret_cast<const char*>(img.x.memory.data()), std::streamsize(img.x.memory.size()));
    return f ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> a(argv + 1, argv + argc);
    auto opt = [&](const char* k) {
        auto it = std::find(a.begin(), a.end(), k);
        if (it == a.end() || it + 1 == a.end()) return std::string();
        std::string v = *(it + 1);
        a.erase(it, it + 2);
        return v;
    };
    std::string out = opt("--out");
    std::string name = opt("--name");
    std::string library = opt("--library");
    std::string update = opt("--update");
    auto add_flag = std::find(a.begin(), a.end(), "--add");
    bool add = add_flag != a.end();
    if (add) a.erase(add_flag);
    if (!a.empty() && a[0] == "--sign" && a.size() >= 2 && !out.empty())
        return Sign(out, std::vector<fs::path>(a.begin() + 1, a.end()), add);
    if (a.size() == 2 && a[0] == "--image" && !out.empty()) return WriteImage(a[1], update, out);
    if (a.size() != 2) {
        std::fprintf(stderr,
                     "usage: xex_symbols <game.xex> <sdk>/xdk [--library <exe>.dll] [--out config/game.toml] [--name game]\n"
                     "       xex_symbols --sign <config.toml>... --out xdk/<build>/signatures.toml [--add]\n"
                     "       xex_symbols --image <game.xex> [--update <title update package>] --out image.bin\n");
        return 1;
    }
    return Scan({a[0], a[1], out, name.empty() ? "game" : name, library});
}
