#include "analysis.h"

#include <algorithm>
#include <cstdio>
#include <optional>
#include <unordered_set>

using ppc::Insn;
using ppc::Op;

namespace {

constexpr uint32_t kThunkSize = 16;
constexpr uint32_t kSprCtr = 9;
constexpr uint32_t kSprLr = 8;
constexpr size_t kTableWindow = 128;
constexpr uint32_t kMaxTableEntries = 4096;
constexpr uint32_t kPadding = 0;

// BO 0x14: branch always
bool Always(uint32_t bo) { return (bo & 0x14) == 0x14; }

bool EndsPath(const Insn& i) {
    switch (i.op) {
        case Op::b: return !i.Link();
        case Op::bc:
        case Op::bclr:
        case Op::bcctr: return !i.Link() && Always(i.Bo());
        case Op::tw:
        case Op::twi: return i.Rt() == 31 && !i.DebugPrint();
        default: return false;
    }
}

// GPR written, for the jump table walk
int GprWritten(const Insn& i) {
    switch (i.op) {
        case Op::lwz: case Op::lwzu: case Op::lbz: case Op::lbzu: case Op::lhz: case Op::lhzu: case Op::lha:
        case Op::lhau: case Op::ld: case Op::ldu: case Op::lwa: case Op::lwzx: case Op::lwzux: case Op::lbzx:
        case Op::lbzux: case Op::lhzx: case Op::lhzux: case Op::lhax: case Op::lhaux: case Op::lwax: case Op::lwaux:
        case Op::ldx: case Op::ldux: case Op::lwarx: case Op::ldarx: case Op::lwbrx: case Op::lhbrx:
        case Op::addi: case Op::addis: case Op::addic: case Op::addic_dot: case Op::mulli: case Op::subfic:
        case Op::add: case Op::addc: case Op::adde: case Op::addme: case Op::addze: case Op::subf: case Op::subfc:
        case Op::subfe: case Op::subfme: case Op::subfze: case Op::neg: case Op::mullw: case Op::mulld:
        case Op::mulhw: case Op::mulhwu: case Op::mulhd: case Op::mulhdu: case Op::divw: case Op::divwu:
        case Op::divd: case Op::divdu: case Op::mfspr: case Op::mftb: case Op::mfcr: case Op::mfmsr:
            return int(i.Rt());
        case Op::ori: case Op::oris: case Op::xori: case Op::xoris: case Op::andi_dot: case Op::andis_dot:
        case Op::rlwimi: case Op::rlwinm: case Op::rlwnm: case Op::rldicl: case Op::rldicr: case Op::rldic:
        case Op::rldimi: case Op::rldcl: case Op::rldcr: case Op::and_: case Op::andc: case Op::or_: case Op::orc:
        case Op::xor_: case Op::nor: case Op::nand: case Op::eqv: case Op::slw: case Op::srw: case Op::sraw:
        case Op::srawi: case Op::sld: case Op::srd: case Op::srad: case Op::sradi: case Op::extsb: case Op::extsh:
        case Op::extsw: case Op::cntlzw: case Op::cntlzd:
            return int(i.Ra());
        default:
            return -1;
    }
}

// update forms also write the base
bool UpdatesBase(Op op) {
    switch (op) {
        case Op::lwzu: case Op::lbzu: case Op::lhzu: case Op::lhau: case Op::ldu: case Op::lwzux: case Op::lbzux:
        case Op::lhzux: case Op::lhaux: case Op::lwaux: case Op::ldux: case Op::lfsu: case Op::lfdu: case Op::lfsux:
        case Op::lfdux: case Op::stwu: case Op::stbu: case Op::sthu: case Op::stdu: case Op::stwux: case Op::stbux:
        case Op::sthux: case Op::stdux: case Op::stfsu: case Op::stfdu: case Op::stfsux: case Op::stfdux:
            return true;
        default:
            return false;
    }
}

// Jump table walk: unmodelled values are symbols
struct Value {
    enum Kind : uint8_t { kSymbol, kConst, kEntry };
    Kind kind = kSymbol;
    uint64_t id = 0;
    uint32_t value = 0;
    uint32_t scale = 1;
    uint32_t max = 0;      // 0 if unknown
    uint32_t size = 0;
    int shift = 0;
    uint32_t base = 0;
    bool relative = false;

    static Value Const(uint32_t v) {
        Value r;
        r.kind = kConst;
        r.value = v;
        return r;
    }

    static Value Symbol(uint64_t id) {
        Value r;
        r.id = id;
        return r;
    }
};

uint64_t Mix(uint64_t a, uint64_t b) { return (a ^ b) * 0x100000001B3ull + 0x9E3779B97F4A7C15ull; }

uint64_t LiveIn(uint32_t r) { return uint64_t(r) + 1; }

// a byte load or mask bounds the index without a compare
uint32_t ValueMax(const Insn& i) {
    switch (i.op) {
        case Op::lbz: case Op::lbzx: case Op::lbzu: case Op::lbzux: return 0xFF;
        case Op::andi_dot: return i.Uimm();
        case Op::rlwinm: return i.Sh() == 0 && i.Me() == 31 ? 0xFFFFFFFFu >> i.Mb() : 0;
        default: return 0;
    }
}

struct Regs {
    Value r[32];
    Value ctr;
    std::unordered_map<uint64_t, uint32_t> bounds;

    Regs() {
        for (uint32_t i = 0; i < 32; i++) r[i] = Value::Symbol(LiveIn(i));
    }

    // register 0 reads as zero
    Value Base(uint32_t ra) const { return ra ? r[ra] : Value::Const(0); }
};

Value Fresh(const Insn& i) { return Value::Symbol(Mix(i.addr, 0xF00D)); }

// also with a constant added
Value AsIndex(const Value& v) {
    if (v.kind != Value::kEntry) return v;
    Value index = Value::Symbol(Mix(v.id, v.value));
    if (v.relative) return Value::Symbol(Mix(Mix(index.id, uint32_t(v.shift)), v.base));
    index.scale = 1u << v.shift;
    return index;
}

Value TableLoad(const Value& a, const Value& b, uint32_t size, const Insn& i) {
    const Value& table = a.kind == Value::kConst ? a : b;
    Value index = AsIndex(a.kind == Value::kConst ? b : a);
    if (table.kind != Value::kConst || index.kind != Value::kSymbol) return Fresh(i);
    Value e = index;
    e.kind = Value::kEntry;
    e.value = table.value;
    e.size = size;
    return e;
}

Value Shift(const Value& from, uint32_t sh, const Insn& i) {
    Value v = from.relative ? AsIndex(from) : from;
    if (v.kind == Value::kSymbol && v.scale == 1) {
        Value s = v;
        s.scale = 1u << sh;
        s.max = 0;
        if (v.max && v.max < 0xFFFFFFFFu >> sh) s.max = v.max;
        return s;
    }
    if (v.kind == Value::kEntry && v.shift == 0) {
        Value e = v;
        e.shift = int(sh);
        return e;
    }
    return Fresh(i);
}

Value Add(const Value& a, const Value& b, const Insn& i) {
    if (a.kind == Value::kConst && b.kind == Value::kConst) return Value::Const(a.value + b.value);
    const Value* c = a.kind == Value::kConst ? &a : &b;
    const Value* other = a.kind == Value::kConst ? &b : &a;
    if (c->kind != Value::kConst) return Fresh(i);
    if (other->kind == Value::kSymbol && other->scale == 1) return Value::Symbol(Mix(other->id, c->value));
    if (other->kind == Value::kEntry && !other->relative) {
        Value r = *other;
        r.relative = true;
        r.base = c->value;
        return r;
    }
    return Fresh(i);
}

// reloading the same slot gives the same symbol
bool IsSlotLoad(Op op) { return op == Op::lwz || op == Op::lhz || op == Op::lbz || op == Op::ld; }

void Clobber(Regs& s, const Insn& i) {
    int dest = GprWritten(i);
    if (dest >= 0) {
        s.r[dest] = Fresh(i);
        uint64_t slot = Mix(s.Base(i.Ra()).id, uint32_t(i.Simm()));
        if (IsSlotLoad(i.op)) s.r[dest] = Value::Symbol(Mix(slot, uint32_t(i.op)));
        s.r[dest].max = ValueMax(i);
    }
    if (UpdatesBase(i.op)) s.r[i.Ra()] = Fresh(i);
}

// a call leaves r0, r3 to r12 and ctr to the callee
void ClobberVolatile(Regs& s, const Insn& i) {
    for (uint32_t n = 0; n <= 12; n++)
        if (n != 1 && n != 2) s.r[n] = Value::Symbol(Mix(Fresh(i).id, n));
    s.ctr = Fresh(i);
}

bool IsCall(const Insn& i) {
    bool branch = i.op == Op::b || i.op == Op::bc || i.op == Op::bclr || i.op == Op::bcctr;
    return branch && i.Link();
}

void Step(Regs& s, const Insn& i) {
    if (IsCall(i)) {
        ClobberVolatile(s, i);
        return;
    }
    switch (i.op) {
        case Op::addis:
            s.r[i.Rt()] = Add(s.Base(i.Ra()), Value::Const(i.Uimm() << 16), i);
            return;
        case Op::addi:
            s.r[i.Rt()] = Add(s.Base(i.Ra()), Value::Const(uint32_t(i.Simm())), i);
            return;
        case Op::add:
            s.r[i.Rt()] = Add(s.r[i.Ra()], s.r[i.Rb()], i);
            return;
        case Op::or_:
            if (i.Rt() == i.Rb()) {
                s.r[i.Ra()] = s.r[i.Rt()];
                return;
            }
            break;
        case Op::ori:
        case Op::oris:
            if (!i.Uimm()) {
                s.r[i.Ra()] = s.r[i.Rt()];  // or the no-op some compilers put between
                return;
            }
            break;
        case Op::rlwinm: {
            const Value& v = s.r[i.Rt()];
            bool fits = i.Me() == 31 && v.max && v.max <= 0xFFFFFFFFu >> i.Sh();
            if (i.Mb() == 0 && (i.Me() == 31 - i.Sh() || fits)) {
                s.r[i.Ra()] = Shift(v, i.Sh(), i);
                return;
            }
            break;
        }
        case Op::cmpli: {
            Value v = AsIndex(s.r[i.Ra()]);
            if (v.kind == Value::kSymbol && v.scale == 1) s.bounds[v.id] = i.Uimm();
            return;
        }
        case Op::lwzx:
            s.r[i.Rt()] = TableLoad(s.Base(i.Ra()), s.r[i.Rb()], 4, i);
            return;
        case Op::lhzx:
            s.r[i.Rt()] = TableLoad(s.Base(i.Ra()), s.r[i.Rb()], 2, i);
            return;
        case Op::lbzx:
            s.r[i.Rt()] = TableLoad(s.Base(i.Ra()), s.r[i.Rb()], 1, i);
            return;
        case Op::mtspr:
            if (i.Spr() == kSprCtr) s.ctr = s.r[i.Rt()];
            return;
        default:
            break;
    }
    Clobber(s, i);
}

// Entry count from the index compare, 0 without one
Value TableEntry(const std::vector<Insn>& path, const std::vector<size_t>& joins, uint32_t& count) {
    Value nearest;
    for (size_t n : joins) {
        Regs s;
        for (size_t k = n; k-- > 0;) Step(s, path[k]);
        if (s.ctr.kind != Value::kEntry) continue;
        auto bound = s.bounds.find(s.ctr.id);
        if (bound != s.bounds.end()) {
            count = bound->second + 1;
            return s.ctr;
        }
        if (nearest.kind != Value::kEntry) nearest = s.ctr;
    }
    return nearest;
}

std::optional<uint32_t> EntryTarget(const xex::Image& img, const Value& table, uint32_t index) {
    uint32_t at = table.value + index * table.scale;
    if (!img.Contains(at, table.size)) return std::nullopt;
    const uint8_t* p = img.Ptr(at);
    uint32_t entry = table.size == 4 ? img.U32(at) : table.size == 2 ? uint32_t(p[0] << 8 | p[1]) : p[0];
    return table.relative ? table.base + (entry << table.shift) : entry;
}

}  // namespace

// executable code .pdata doesn't cover is data (embedded shaders)
static bool HasPdata(const xex::Image& img, const xex::Section& s) {
    if (!img.pdata) return true;
    for (uint32_t p = img.pdata; p + 8 <= img.pdata + img.pdata_size; p += 8) {
        uint32_t start = img.U32(p);
        if (start >= s.va && start - s.va < s.size) return true;
    }
    return false;
}

Analysis::Analysis(const xex::Image& image, const Config& config) : img(image), cfg(config) {
    auto is_code = [&](const xex::Section& s) {
        if (cfg.code_sections.empty()) return (s.flags & xex::kExecute) && HasPdata(img, s);
        return std::find(cfg.code_sections.begin(), cfg.code_sections.end(), s.name) != cfg.code_sections.end();
    };
    lo_ = 0xFFFFFFFF;
    for (auto& s : img.sections)
        if (is_code(s)) {
            lo_ = std::min(lo_, s.va);
            hi_ = std::max(hi_, s.va + s.size);
        }
    if (lo_ > hi_) lo_ = hi_;
    cover_.assign((hi_ - lo_) / 4 + 1, kNotCode);
    for (auto& s : img.sections)
        if (is_code(s))
            for (uint32_t a = s.va & ~3u; a + 4 <= s.va + s.size; a += 4) CoverAt(a) = kFree;
}

bool Analysis::IsCode(uint32_t va) const {
    if (va < lo_ || va >= hi_ || hi_ - va < 4 || (va & 3)) return false;
    return CoverAt(va) != kNotCode && CoverAt(va) != kData;
}

Insn Analysis::At(uint32_t va) const {
    uint32_t w = img.U32(va);
    return {va, w, ppc::Decode(w)};
}

void Analysis::MarkData() {
    for (auto& [lo, hi] : cfg.data_ranges)
        for (uint32_t a = lo & ~3u; a < hi; a += 4)
            if (a >= lo_ && a < hi_) CoverAt(a) = kData;
}

// import thunks hold the import record until loaded: never decoded
void Analysis::AddImports() {
    for (auto& lib : img.import_libraries)
        for (auto& im : lib.imports) {
            if (!im.function || im.record < lo_ || im.record >= hi_) continue;
            Function& f = functions[im.record];
            f.kind = Kind::Import;
            f.ordinal = im.ordinal;
            f.library = lib.name;
            for (uint32_t a = im.record; a < im.record + kThunkSize && a < hi_; a += 4) CoverAt(a) = kData;
        }
}

void Analysis::AddSeeds() {
    AddFunction(img.entry);
    // prolog bits 0 to 7, length in words 8 to 29, handler 31
    for (uint32_t p = img.pdata; p && p + 8 <= img.pdata + img.pdata_size; p += 8) {
        uint32_t start = img.U32(p);
        uint32_t words = img.U32(p + 4) >> 8 & 0x3FFFFF;
        if (!AddFunction(start)) continue;
        functions[start].pdata_end = start + words * 4;
        functions[start].handler = img.U32(p + 4) >> 31;
    }
    for (auto& [va, name] : cfg.functions) AddFunction(va);
    for (auto& [entry, va] : cfg.missed)
        if (entry == img.entry) AddFunction(va);
}

bool Analysis::AddFunction(uint32_t va) {
    if (functions.count(va)) return true;
    if (!IsCode(va)) return false;
    functions[va] = {};
    return true;
}

// save/restore helper step; vector steps are li r11 pairs
bool Analysis::IsHelperStep(uint32_t a, Kind kind, uint32_t reg) const {
    Insn i = At(a);
    switch (kind) {
        case Kind::SaveGpr: return i.op == Op::std && i.Ra() == 1 && i.Rt() == reg;
        case Kind::RestGpr: return i.op == Op::ld && i.Ra() == 1 && i.Rt() == reg;
        case Kind::SaveFpr: return i.op == Op::stfd && i.Ra() == 12 && i.Rt() == reg;
        case Kind::RestFpr: return i.op == Op::lfd && i.Ra() == 12 && i.Rt() == reg;
        default: break;
    }
    Insn m = At(a + 4);
    bool wide = reg >= 32;
    Op want = wide ? Op::lvx128 : Op::lvx;
    if (kind == Kind::SaveVmx) want = wide ? Op::stvx128 : Op::stvx;
    uint32_t vr = wide ? m.Vd128() : m.Rt();
    bool li = i.op == Op::addi && i.Rt() == 11 && i.Ra() == 0;
    return li && m.op == want && m.Ra() == 11 && m.Rb() == 12 && vr == reg;
}

static uint32_t HelperTail(Kind kind) {
    if (kind == Kind::SaveGpr) return 4;
    if (kind == Kind::RestGpr) return 8;
    return 0;
}

// saves or restores up to r31, or v127 for VMX128
bool Analysis::HelperRun(uint32_t blr, Kind kind) {
    bool vmx = kind == Kind::SaveVmx || kind == Kind::RestVmx;
    uint32_t step = vmx ? 8 : 4;
    uint32_t a = blr - HelperTail(kind);
    uint32_t top = 31;
    uint32_t bottom = 14;
    if (vmx && IsCode(a - step) && IsHelperStep(a - step, kind, 127)) {
        top = 127;
        bottom = 64;
    }
    uint32_t reg = top;
    for (; reg >= bottom && IsCode(a - step) && IsHelperStep(a - step, kind, reg); reg--) {
        a -= step;
        Function& f = functions[a];
        f.kind = kind;
        f.reg = uint8_t(reg);
        helper_run_[a] = blr;
    }
    return reg != top;
}

void Analysis::FindHelpers() {
    for (uint32_t a = lo_; a + 4 <= hi_; a += 4) {
        if (!IsCode(a) || At(a).word != 0x4E800020) continue;
        Insn prev = At(a - 4);
        if (prev.op == Op::stw && prev.Rt() == 12 && prev.Ra() == 1) HelperRun(a, Kind::SaveGpr);
        else if (prev.op == Op::mtspr && prev.Spr() == kSprLr && prev.Rt() == 12) HelperRun(a, Kind::RestGpr);
        else if (prev.op == Op::stfd) HelperRun(a, Kind::SaveFpr);
        else if (prev.op == Op::lfd) HelperRun(a, Kind::RestFpr);
        else if (prev.op == Op::stvx || prev.op == Op::stvx128) HelperRun(a, Kind::SaveVmx);
        else if (prev.op == Op::lvx || prev.op == Op::lvx128) HelperRun(a, Kind::RestVmx);
    }
}

// bodies only run on into another entry inside helpers
bool Analysis::FallsInto(uint32_t entry, uint32_t va) const {
    if (va == entry || !functions.count(va)) return false;
    auto a = helper_run_.find(entry);
    auto b = helper_run_.find(va);
    return a == helper_run_.end() || b == helper_run_.end() || a->second != b->second;
}

bool Analysis::IsTail(uint32_t entry, uint32_t target) const {
    if (target != entry && functions.count(target)) return true;
    const Function& f = functions.at(entry);
    return f.pdata_end && (target < entry || target >= f.pdata_end);
}

void Analysis::Branch(uint32_t entry, uint32_t target, Walked& w, std::vector<uint32_t>& todo) const {
    if (IsTail(entry, target)) w.calls.push_back(target);
    else todo.push_back(target);
}

Analysis::Walked Analysis::Walk(uint32_t entry) {
    Walked w;
    std::unordered_set<uint32_t> seen;
    std::vector<uint32_t> todo{entry};
    const std::vector<uint32_t>& labels = functions.at(entry).labels;
    todo.insert(todo.end(), labels.begin(), labels.end());
    auto end = cfg.function_ends.find(entry);
    uint32_t limit = end != cfg.function_ends.end() && end->second ? end->second : 0xFFFFFFFF;
    while (!todo.empty()) {
        uint32_t a = todo.back();
        todo.pop_back();
        for (;;) {
            if (seen.count(a) || a >= limit || FallsInto(entry, a)) break;
            if (!IsCode(a)) {
                w.ok = false;
                break;
            }
            Insn i = At(a);
            if (i.op == Op::invalid) {
                w.ok = false;
                break;
            }
            seen.insert(a);
            if ((i.op == Op::b || i.op == Op::bc) && i.Link()) w.calls.push_back(i.Target());
            else if (i.op == Op::b || i.op == Op::bc) Branch(entry, i.Target(), w, todo);
            if (i.op == Op::bcctr && !i.Link() && Always(i.Bo()) && ResolveTable(a))
                for (uint32_t t : jump_tables[a].targets) Branch(entry, t, w, todo);
            if (EndsPath(i)) break;
            a += 4;
        }
    }
    w.body.assign(seen.begin(), seen.end());
    std::sort(w.body.begin(), w.body.end());
    return w;
}

bool Analysis::ResolveTable(uint32_t bctr) {
    if (jump_tables.count(bctr)) return true;
    if (unresolved.count(bctr)) return false;
    auto sw = cfg.switches.find(bctr);
    if (sw != cfg.switches.end()) {
        jump_tables[bctr] = {bctr, sw->second};
        return true;
    }
    Path path = PathTo(bctr);
    uint32_t count = 0;
    Value v = TableEntry(path.insns, path.joins, count);
    if (v.kind != Value::kEntry) return false;
    bool by_max = !count && v.max;
    if (by_max) count = v.max + 1;
    if (!count && v.size == 4 && !v.relative && v.value == bctr + 4) count = InlineTableCount(v.value);
    // unchecked: ends at the first entry outside the function
    uint32_t owner = PdataOwner(bctr);
    if (!count && owner && bctr + 4 < functions.at(owner).pdata_end) {
        for (auto t = EntryTarget(img, v, 0); t && IsCode(*t) && PdataOwner(*t) == owner; t = EntryTarget(img, v, count))
            count++;
    }
    JumpTable jt{bctr, {}};
    for (uint32_t k = 0; count && count <= kMaxTableEntries && k < count; k++) {
        std::optional<uint32_t> target = EntryTarget(img, v, k);
        if (!target || !IsCode(*target)) break;
        jt.targets.push_back(*target);
    }
    // index-type-bounded tables end at the first non-code entry
    if (by_max && jt.targets.size() > 1) count = uint32_t(jt.targets.size());
    if (!count || jt.targets.size() != count) {
        unresolved.insert(bctr);
        return false;
    }
    for (uint32_t a = v.value & ~3u; a < v.value + count * v.scale; a += 4)
        if (a >= lo_ && a < hi_ && CoverAt(a) == kFree) CoverAt(a) = kData;
    for (uint32_t target : jt.targets) sources_.emplace(target, bctr);
    jump_tables[bctr] = std::move(jt);
    return true;
}

// at a join the path that falls in, else a branch to it
Analysis::Path Analysis::PathTo(uint32_t bctr) const {
    Path path;
    std::unordered_set<uint32_t> seen;
    uint32_t a = bctr;
    while (path.insns.size() < kTableWindow) {
        auto source = sources_.find(a);
        if (IsCode(a - 4) && !EndsPath(At(a - 4))) a -= 4;
        else if (source != sources_.end()) a = source->second;
        else break;
        if (!seen.insert(a).second) break;
        path.insns.push_back(At(a));
        if (sources_.count(a)) path.joins.push_back(path.insns.size());
    }
    path.joins.push_back(path.insns.size());
    return path;
}

// unbounded tables after bctr end where the first case starts
uint32_t Analysis::InlineTableCount(uint32_t table) const {
    uint32_t end = 0xFFFFFFFF;
    uint32_t n = 0;
    for (uint32_t at = table; at < end && n < kMaxTableEntries && img.Contains(at, 4); at += 4, n++) {
        uint32_t target = img.U32(at);
        if (!IsCode(target)) return 0;
        if (target > table) end = std::min(end, target);
    }
    return end == 0xFFFFFFFF ? 0 : n;
}

void Analysis::FindSources() {
    for (uint32_t a = lo_; a + 4 <= hi_; a += 4) {
        if (!IsCode(a)) continue;
        Insn i = At(a);
        if ((i.op != Op::b && i.op != Op::bc) || i.Link()) continue;
        // the nearest before the target, else the first after it
        uint32_t target = i.Target();
        if (a < target || !sources_.count(target)) sources_[target] = a;
    }
}

// direct call targets and branches out of .pdata are functions
void Analysis::Fixpoint() {
    std::vector<uint32_t> todo;
    for (auto& [va, f] : functions)
        if (f.kind != Kind::Import) todo.push_back(va);
    std::unordered_set<uint32_t> walked;
    while (!todo.empty()) {
        uint32_t entry = todo.back();
        todo.pop_back();
        if (!walked.insert(entry).second) continue;
        for (uint32_t t : Walk(entry).calls)
            if (!functions.count(t) && AddFunction(t)) todo.push_back(t);
    }
}

// code pointers from data and lis/addi pairs become entries
void Analysis::SeedPointers() {
    std::vector<uint32_t> targets;
    for (auto& s : img.sections) {
        if (s.flags & xex::kExecute) continue;
        for (uint32_t a = s.va; img.Contains(a, 4) && a + 4 <= s.va + s.size; a += 4) {
            uint32_t v = img.U32(a);
            if (IsCode(v)) targets.push_back(v);
        }
    }
    size_t from_data = targets.size();
    std::unordered_set<uint32_t> outside;  // made in another function, so no jump table bases
    for (auto& [entry, body] : bodies_) {
        Regs r;
        for (uint32_t a : body) {
            Insn i = At(a);
            Step(r, i);
            if (i.op != Op::addi || r.r[i.Rt()].kind != Value::kConst || !IsCode(r.r[i.Rt()].value)) continue;
            uint32_t v = r.r[i.Rt()].value;
            targets.push_back(v);
            if (!std::binary_search(body.begin(), body.end(), v)) outside.insert(v);
        }
    }
    for (size_t k = 0; k < targets.size(); k++) {
        uint32_t t = targets[k];
        if (functions.count(t) || At(t).op == Op::invalid) continue;
        // leaf reached after a call that never returns
        if (PastPdataEnd(t)) {
            AddFunction(t);
            continue;
        }
        // a leaf with no .pdata that other leaves jump to
        bool starts = EndsPath(At(t - 4)) || img.U32(t - 4) == kPadding;
        if ((k < from_data || outside.count(t)) && CoverAt(t) == kBody && !PdataOwner(t) && starts) {
            AddFunction(t);
            continue;
        }
        if (CoverAt(t) == kBody || PdataOwner(t)) data_labels.insert(t);
        AddCode(t);
    }
}

// 0 if none
uint32_t Analysis::PdataOwner(uint32_t va) const {
    auto it = functions.upper_bound(va);
    while (it != functions.begin()) {
        --it;
        if (it->second.pdata_end) return va > it->first && va < it->second.pdata_end ? it->first : 0;
    }
    return 0;
}

bool Analysis::PastPdataEnd(uint32_t va) const {
    auto it = functions.upper_bound(va);
    if (it == functions.begin()) return false;
    --it;
    return it->second.pdata_end && va >= it->second.pdata_end;
}

// stray code joins its .pdata function, else its own
void Analysis::AddCode(uint32_t va) {
    if (CoverAt(va) == kBody) return;
    uint32_t owner = PdataOwner(va);
    if (owner) functions[owner].labels.push_back(va);
    else AddFunction(va);
}

// unreached code: each decodable run starts a function
void Analysis::GapFill() {
    for (uint32_t a = lo_; a + 4 <= hi_; a += 4) {
        if (!IsCode(a) || CoverAt(a) != kFree || img.U32(a) == kPadding || At(a).op == Op::invalid) continue;
        AddCode(a);
        uint32_t entry = functions.count(a) ? a : PdataOwner(a);
        for (uint32_t b : Walk(entry).body)
            if (CoverAt(b) == kFree) CoverAt(b) = kBody;
    }
}

// Hardware registers

namespace {

constexpr uint32_t kGpuRegisters = 0x7FC8;  // upper halves of their addresses
constexpr uint32_t kXmaRegisters = 0x7FEA;
constexpr uint32_t kXmaRegistersShifted = 0x1FFA;  // with 0x8000 or more, an index is added before a shift by 2
// ring kick, terminate, display, scanline: behind checks
constexpr uint32_t kSkippedRegisters[] = {0x7FC80714, 0x7FC83214, 0x7FC83408, 0x7FC86110, 0x7FC86530, 0x7FC86584};

struct Uses {
    uint32_t reg = 0;
    std::vector<uint32_t> calls;
    std::vector<uint32_t> constants;
};

// a displacement form load or store with a known base
std::optional<uint32_t> KnownAddress(const Regs& s, const Insn& i) {
    uint32_t primary = i.word >> 26;
    bool ds_form = primary == 58 || primary == 62;
    if (!ds_form && (primary < 32 || primary > 55)) return std::nullopt;
    Value base = s.Base(i.Ra());
    if (base.kind != Value::kConst) return std::nullopt;
    return base.value + uint32_t(ds_form ? i.Ds() : i.Simm());
}

bool IsHardware(uint32_t address) {
    return address >> 16 == kGpuRegisters &&
           std::find(std::begin(kSkippedRegisters), std::end(kSkippedRegisters), address) == std::end(kSkippedRegisters);
}

Uses UsesOf(const Analysis& an, uint32_t entry) {
    Uses uses;
    Regs s;
    for (uint32_t a : an.Body(entry)) {
        Insn i = an.At(a);
        if (std::optional<uint32_t> address = KnownAddress(s, i)) {
            uses.constants.push_back(*address);
            if (IsHardware(*address)) uses.reg = *address;
        }
        if (i.op == Op::b || i.op == Op::bc) uses.calls.push_back(i.Target());
        const Value& low = s.r[i.Rt()];
        bool shifted = i.op == Op::ori && i.Uimm() >= 0x8000 && low.kind == Value::kConst &&
                       low.value == kXmaRegistersShifted << 16;
        bool loaded = i.op == Op::addis && i.Ra() == 0 && i.Uimm() == kXmaRegisters;
        if (shifted || loaded) uses.reg = kXmaRegisters << 16;
        Step(s, i);
        if (i.op != Op::addi && i.op != Op::addis) continue;
        const Value& v = s.r[i.Rt()];
        if (v.kind == Value::kConst) uses.constants.push_back(v.value);
    }
    return uses;
}

}  // namespace

std::vector<HostNeed> Analysis::HostNeeds(const std::set<uint32_t>& replaced) const {
    constexpr int kPointers = 3;     // followed from a constant to a table of functions
    constexpr size_t kCallers = 3;
    std::unordered_map<uint32_t, Uses> uses;
    std::unordered_set<uint32_t> starts;  // of tables: one ends where the next begins
    for (auto& [entry, f] : functions) {
        if (f.kind == Kind::Import) uses[entry] = {};
        if (f.kind != Kind::Code) continue;
        Uses& u = uses[entry] = UsesOf(*this, entry);
        starts.insert(u.constants.begin(), u.constants.end());
    }
    std::map<uint32_t, uint32_t> caller;
    std::vector<uint32_t> reached;
    std::unordered_set<uint32_t> tables;
    auto reach = [&](uint32_t target, uint32_t from) {
        if (uses.count(target) && caller.emplace(target, from).second) reached.push_back(target);
    };
    auto follow = [&](uint32_t address, uint32_t from) {
        for (int depth = 0; depth <= kPointers; depth++) {
            reach(address, from);
            if (address % 4 || IsCode(address) || !img.Contains(address, 4) || !tables.insert(address).second) return;
            uint32_t a = address;
            do {
                if (!img.Contains(a, 4) || !IsCode(img.U32(a))) break;
                reach(img.U32(a), from);
                a += 4;
            } while (!starts.count(a));
            address = img.U32(address);
        }
    };
    std::vector<HostNeed> found;
    reach(img.entry, 0);
    for (size_t k = 0; k < reached.size(); k++) {
        uint32_t function = reached[k];
        if (replaced.count(function)) continue;
        const Uses& u = uses.at(function);
        for (uint32_t target : u.calls) reach(target, function);
        for (uint32_t address : u.constants) follow(address, function);
        bool import = functions.at(function).kind == Kind::Import;
        if ((!u.reg && !import) || cfg.overridden.count(function)) continue;
        HostNeed need{function, u.reg, {}};
        for (uint32_t c = caller[function]; c && need.callers.size() < kCallers; c = caller[c]) need.callers.push_back(c);
        found.push_back(need);
    }
    return found;
}

void Analysis::Finish() {
    bodies_.clear();
    for (auto& [va, f] : functions) {
        if (f.kind == Kind::Import) continue;
        bodies_[va] = Walk(va).body;
        for (uint32_t b : bodies_[va]) CoverAt(b) = kBody;
    }
}

void Analysis::Run() {
    MarkData();
    FindSources();
    AddImports();
    FindHelpers();
    AddSeeds();
    Fixpoint();
    Finish();
    if (cfg.pointer_seeds) {
        SeedPointers();
        Fixpoint();
        Finish();
    }
    if (cfg.gap_fill) {
        GapFill();
        Fixpoint();
        Finish();
    }
    size_t tables = jump_tables.size();
    std::fprintf(stderr, "functions %zu, jump tables %zu, unresolved %zu, data labels %zu\n", functions.size(), tables,
                 unresolved.size(), data_labels.size());
}
