#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ppc_decode.h"
#include "xex/xex.h"

struct Hook {
    struct Exit {
        bool set = false;
        bool ret = false;
        uint32_t to = 0;
    };
    uint32_t at = 0;
    std::string call;
    bool after = false;
    Exit on_true;
    Exit on_false;
    std::optional<std::vector<std::string>> regs;
    bool Returns() const { return on_true.set || on_false.set; }
};

// title update: config addresses stay the base image's
struct Update {
    std::string sha1;
    std::map<uint32_t, uint32_t> addresses;
    std::map<std::string, uint32_t> data;     // such as class field offsets
};

struct Config {
    std::string xex_path;
    std::vector<Update> updates;
    uint32_t title = 0;  // 0 = unchecked
    uint32_t entry = 0;
    std::set<uint32_t> trace;
    std::string out_dir;
    std::string library;  // named in exports.def
    std::vector<std::string> code_sections;  // empty: every executable section
    uint32_t partitions = 128;
    std::map<uint32_t, std::string> functions;
    std::set<std::pair<uint32_t, uint32_t>> missed;  // an image's entry point, code the game reached in it unrecompiled
    // 0 = not in this image
    std::map<std::string, uint32_t> symbols;
    std::set<uint32_t> overridden;
    std::map<std::string, uint32_t> data;
    std::map<std::string, uint32_t> layout;
    // other releases, each from its own config
    std::vector<std::string> releases;
    std::vector<std::string> layout_keys;
    std::string release_of;
    std::vector<std::string> modules;  // the title's own DLLs, paths from the xex's folder
    uint32_t module_partitions = 16;
    std::vector<std::pair<uint32_t, uint32_t>> data_ranges;  // end exclusive
    bool gap_fill = true;
    bool pointer_seeds = true;
    std::multimap<uint32_t, Hook> hooks;
    std::map<uint32_t, uint32_t> function_ends;
    std::map<uint32_t, std::vector<uint32_t>> switches;
};

// save/restore helpers: store or load runs ending in blr
enum class Kind : uint8_t { Code, Import, SaveGpr, RestGpr, SaveFpr, RestFpr, SaveVmx, RestVmx };

struct Function {
    Kind kind = Kind::Code;
    uint8_t reg = 0;
    uint16_t ordinal = 0;
    std::string library;
    uint32_t pdata_end = 0;  // 0 if none
    bool handler = false;  // it has an exception handler
    std::vector<uint32_t> labels;  // such as catch continuations
};

struct JumpTable {
    uint32_t bctr = 0;
    std::vector<uint32_t> targets;
};

// an import or register the host lacks
struct HostNeed {
    uint32_t function = 0;
    uint32_t reg = 0;  // 0 for an import
    std::vector<uint32_t> callers;  // nearest first
};

class Analysis {
public:
    Analysis(const xex::Image& img, const Config& cfg);
    void Run();

    bool IsCode(uint32_t va) const;
    uint32_t CodeBase() const { return lo_; }
    uint32_t CodeEnd() const { return hi_; }
    ppc::Insn At(uint32_t va) const;
    const std::vector<uint32_t>& Body(uint32_t entry) const { return bodies_.at(entry); }
    // what the title reaches without passing through a replaced function
    std::vector<HostNeed> HostNeeds(const std::set<uint32_t>& replaced) const;

    const xex::Image& img;
    const Config& cfg;
    std::map<uint32_t, Function> functions;
    std::unordered_map<uint32_t, JumpTable> jump_tables;
    std::set<uint32_t> data_labels;
    std::set<uint32_t> unresolved;

private:
    enum Cover : uint8_t { kNotCode, kFree, kData, kBody };

    struct Walked {
        std::vector<uint32_t> body;
        std::vector<uint32_t> calls;
        bool ok = true;
    };

    struct Path {
        std::vector<ppc::Insn> insns;  // newest first
        std::vector<size_t> joins;     // how many of them go back to each join, then all of them
    };

    uint32_t lo_ = 0;
    uint32_t hi_ = 0;
    std::vector<uint8_t> cover_;
    std::map<uint32_t, uint32_t> helper_run_;
    std::unordered_map<uint32_t, uint32_t> sources_;  // branch or jump table target to an instruction jumping there
    std::unordered_map<uint32_t, std::vector<uint32_t>> bodies_;

    Cover& CoverAt(uint32_t va) { return reinterpret_cast<Cover&>(cover_[(va - lo_) / 4]); }
    Cover CoverAt(uint32_t va) const { return Cover(cover_[(va - lo_) / 4]); }

    void MarkData();
    void AddImports();
    void AddSeeds();
    void FindHelpers();
    bool IsHelperStep(uint32_t a, Kind kind, uint32_t reg) const;
    bool HelperRun(uint32_t blr, Kind kind);
    bool FallsInto(uint32_t entry, uint32_t va) const;
    bool IsTail(uint32_t entry, uint32_t target) const;
    Walked Walk(uint32_t entry);
    void Branch(uint32_t entry, uint32_t target, Walked& w, std::vector<uint32_t>& todo) const;
    bool ResolveTable(uint32_t bctr);
    Path PathTo(uint32_t bctr) const;
    uint32_t InlineTableCount(uint32_t table) const;
    void FindSources();
    bool AddFunction(uint32_t va);
    uint32_t PdataOwner(uint32_t va) const;
    void AddCode(uint32_t va);
    bool PastPdataEnd(uint32_t va) const;
    void Fixpoint();
    void SeedPointers();
    void GapFill();
    void Finish();
};
