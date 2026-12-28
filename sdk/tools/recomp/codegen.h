#pragma once
#include <bitset>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "analysis.h"

// Guest registers are C++ locals, loaded at entry and after calls
struct RegSet {
    std::bitset<32> gpr;
    std::bitset<32> fpr;
    std::bitset<128> vr;
    std::bitset<8> cr;
    bool ctr = false;
    bool lr = false;
    bool ca = false;
    bool ov = false;
    bool so = false;
    bool operator==(const RegSet&) const = default;
};

struct Sync {
    bool all = false;
    RegSet dirty;
    bool operator==(const Sync&) const = default;
};

struct Summary {
    bool all = false;  // indirect calls, imports, hooks, overrides
    RegSet touched;
    RegSet written;
    std::vector<uint32_t> callees;
};

// registers whose value is still needed
struct Needed {
    RegSet sure;
    RegSet guess;
    RegSet through;  // not written on some path to the end
    bool operator==(const Needed&) const = default;
};

// instructions up to a call at most, for liveness.cpp
struct Step {
    enum class Call : uint8_t { None, Any, Hook };  // a hook without regs reads every register
    RegSet read;   // before the step writes it
    RegSet homed;  // read only to save varargs
    RegSet wrote;  // on every path
    Call call = Call::None;
    uint32_t at = 0;      // the call's address
    uint32_t callee = 0;  // 0 through a pointer
    bool returns = false;
    bool runs_on = true;
    bool skips = false;   // the call is conditional
    bool leaves = false;  // for code the recompiler does not know
    std::vector<uint32_t> jumps;  // labels
    std::vector<uint32_t> tails;  // functions it goes on in, 0 if unknown
    Needed in;
};

struct Flow {
    std::vector<Step> steps;
    std::map<uint32_t, size_t> labels;  // to the step that starts there
    Needed in;
    RegSet results;  // what its callers can still read once it returns
};

// title update or another release; the exe side is the base image
struct Canonical {
    const Config* base = nullptr;
    std::vector<uint32_t> stubs;
    std::string sha1;  // "" for a release
    std::unordered_map<uint32_t, uint32_t> names;
};

class CodeGen {
public:
    CodeGen(const Analysis& an, std::filesystem::path out, const Canonical* canon = nullptr, bool module = false)
        : an_(an), out_(std::move(out)), canon_(canon), module_(module) {}
    bool Run();

private:
    const Analysis& an_;
    std::filesystem::path out_;
    const Canonical* canon_;
    bool module_;  // a DLL of the title's own: no host side but its tables
    std::map<uint32_t, uint32_t> import_slots_;
    uint32_t code_base_ = 0;
    uint32_t code_words_ = 0;
    std::unordered_map<uint32_t, Summary> summaries_;
    bool summarizing_ = false;
    std::unordered_map<uint32_t, Flow> flows_;
    std::unordered_map<uint32_t, RegSet> after_call_;  // by call address: read once it returns
    RegSet any_results_;  // same, over calls to unknown functions
    bool needed_grew_ = false;

    uint32_t entry_ = 0;
    std::set<uint32_t> body_set_;
    std::set<uint32_t> labels_;
    RegSet used_;
    RegSet written_;
    Sync sync_;
    bool reachable_ = true;
    bool conditional_ = false;
    bool first_pass_ = true;
    std::map<uint32_t, Sync> label_in_;
    std::map<uint32_t, Sync> label_out_;
    std::string body_;
    std::set<uint32_t> jumps_;
    // vector registers holding an lvlx or lvrx half
    struct Half {
        bool left = false;
        uint32_t at = 0;
    };
    std::map<uint32_t, Half> halves_;
    std::set<uint32_t> half_loads_;  // each keeps its address in a local
    bool to_context_ = false;   // r1 comes from a saved context, blr may go elsewhere
    std::vector<uint32_t> resume_at_;  // emitting the function entered at these, not at its start
    bool unknown_calls_ = false;
    std::vector<uint32_t> callees_;
    uint32_t callee_ = 0;
    const RegSet* hook_regs_ = nullptr;
    const RegSet* keep_ = nullptr;  // worth storing on this line, null for all
    Step step_;
    std::set<uint32_t> reloads_;
    std::set<uint32_t> exact_called_;
    std::map<uint32_t, uint32_t> resume_points_;  // where an exception can go on, to its function
    std::set<uint32_t> local_;
    size_t insn_count_ = 0;
    std::map<std::string, size_t> unimpl_;

    void Line(std::string s);
    void Leave(const std::string& line, const RegSet& keep);
    void Reach(uint32_t label);
    void EnterLabel(uint32_t label);

    std::string R(uint32_t n);
    std::string Rw(uint32_t n);
    std::string Ra0(uint32_t n);  // register 0 reads as zero
    std::string F(uint32_t n);
    std::string Fw(uint32_t n);
    std::string V(uint32_t n);
    std::string Vw(uint32_t n);
    std::string Cr(uint32_t n);
    std::string Crw(uint32_t n);
    std::string CrBit(uint32_t bit);
    std::string CrBitW(uint32_t bit);
    std::string Ctr();
    std::string CtrW();
    std::string Lr();
    std::string LrW();
    std::string Ca();
    std::string CaW();
    std::string So();
    std::string SoW();
    std::string Ov();
    std::string OvW();

    std::string Sub(uint32_t entry) const;
    const Config& SymbolConfig() const;
    void Summarize(const std::vector<uint32_t>& funcs);
    const Summary* Exact(uint32_t target) const;
    bool Replaced(uint32_t target) const;

    // which registers are still needed (liveness.cpp)
    void EndStep();
    void FindNeeded(const std::vector<uint32_t>& funcs);
    void FollowBack(Flow& flow);
    Needed AfterStep(Flow& flow, size_t k);
    Needed BeforeCall(const Flow& flow, const Step& step, const Needed& after);
    RegSet Results(uint32_t entry) const;
    RegSet Arguments(uint32_t callee, uint32_t at) const;
    RegSet TailArguments(uint32_t to) const;
    bool BeginFunction(uint32_t entry);
    std::string EmitFunction(uint32_t entry);
    std::vector<uint32_t> ResumePoints(uint32_t entry) const;
    std::string EmitResume(uint32_t entry);
    std::string ResumeTable() const;
    bool LoadsContext() const;
    bool SmallBody(uint32_t entry) const;
    std::string EmitLocalCopy(uint32_t entry);
    std::string EmitImport(uint32_t entry, uint32_t slot);
    std::string RegisterBlock(const RegSet& set, bool spill) const;
    void EmitPass(const std::vector<uint32_t>& body, bool entry_first);
    std::string Declarations() const;
    void CollectLabels(const std::vector<uint32_t>& body);
    void EmitBody(const std::vector<uint32_t>& body);
    void EmitFallthrough(uint32_t next);
    bool CheckHooks(const std::vector<uint32_t>& funcs) const;
    void EmitHooks(uint32_t va, bool after);
    void WriteSymbols(std::vector<uint32_t>& absent) const;
    void WriteShared(const std::vector<uint32_t>& funcs, const std::vector<uint32_t>& absent) const;
    void WritePartitions(const std::vector<uint32_t>& funcs);
    void WriteMapping(const std::vector<uint32_t>& funcs, const std::vector<uint32_t>& stubs,
                      const std::vector<uint32_t>& absent) const;
    std::string SymbolTable(const std::vector<uint32_t>& absent) const;
    mutable std::string symbols_key_;  // exe and DLL agree on it
    std::string ImageTables(const std::vector<uint32_t>& funcs) const;
    void WriteStats(const std::vector<uint32_t>& funcs) const;
    void WriteModuleTables(const std::vector<uint32_t>& funcs) const;
    void WriteDefs() const;
    void WriteHostBodies(const std::vector<uint32_t>& stubs, const std::vector<uint32_t>& absent) const;

    void EmitInsn(const ppc::Insn& i);
    bool EmitBranch(const ppc::Insn& i);
    std::string BranchCond(const ppc::Insn& i);
    std::string Jump(uint32_t from, uint32_t to);
    std::string TailCall(uint32_t to);
    std::string CallPointer(const std::string& target) const;
    std::string CallImport(uint32_t slot) const;
    void EmitCall(const ppc::Insn& i, uint32_t target);
    void EmitPointerCall(const ppc::Insn& i, const std::string& cond, const char* before, const std::string& target);
    void EmitHelper(uint32_t entry, bool tail);
    void EmitIndirect(const ppc::Insn& i);
    void Unimpl(const ppc::Insn& i);

    bool EmitArith(const ppc::Insn& i);
    bool EmitMultiplyDivide(const ppc::Insn& i, const std::string& d, const std::string& a, const std::string& b);
    void EmitOverflowing(const ppc::Insn& i, const char* builtin, const std::string& a, const std::string& b);
    bool EmitLogical(const ppc::Insn& i);
    bool EmitLogicalImmediate(const ppc::Insn& i);
    bool EmitRotate(const ppc::Insn& i);
    bool EmitCompare(const ppc::Insn& i);
    bool EmitLoadStore(const ppc::Insn& i);
    bool EmitAtomicOrMultiple(const ppc::Insn& i);
    std::string EffectiveAddress(const ppc::Insn& i, bool indexed, bool ds);
    std::string Displaced(const ppc::Insn& i, bool ds);
    bool EmitSystem(const ppc::Insn& i);
    bool EmitSpr(const ppc::Insn& i);
    bool EmitConditionRegister(const ppc::Insn& i);
    bool EmitTrap(const ppc::Insn& i);
    bool EmitFloat(const ppc::Insn& i);
    void EmitFloatAccess(const ppc::Insn& i, bool single, bool store, bool update, bool indexed);
    void EmitFloatArith(const ppc::Insn& i, const char* expr, bool single);
    bool EmitFloatControl(const ppc::Insn& i);
    bool EmitVector(const ppc::Insn& i);
    std::string VecExpr(const ppc::Insn& i, const char* expr, bool wide);
    void EmitVectorAccess(const ppc::Insn& i, const char* expr, bool store, bool wide);
    std::string JoinedLoad(uint32_t a, uint32_t b) const;
    bool EmitVectorPermute(const ppc::Insn& i);
    std::string ShiftDouble(const ppc::Insn& i);
    std::string PermuteWords(const ppc::Insn& i);
    std::string RotateInsert(const ppc::Insn& i);
    void RecordCr0(const std::string& value);
};

std::string Fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
void Add(RegSet& into, const RegSet& from);
RegSet Both(const RegSet& a, const RegSet& b);
RegSet Without(const RegSet& a, const RegSet& b);
