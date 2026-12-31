#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "codegen.h"

using ppc::Insn;
using ppc::Op;

namespace {

const char* const kCrBits[] = {"lt", "gt", "eq", "so"};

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

// std of an argument register to its home slot
bool HomesArgument(const Insn& i) {
    constexpr int32_t kFirstHome = 16;
    return i.op == Op::std && i.Ra() == 1 && i.Rt() > 3 && i.Rt() <= 10 &&
           i.Ds() == kFirstHome + 8 * (int32_t(i.Rt()) - 3);
}

bool IsHelper(Kind k) { return k != Kind::Code && k != Kind::Import; }

}  // namespace

std::string Fmt(const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    va_list again;
    va_copy(again, ap);
    char buf[256];
    size_t n = size_t(std::vsnprintf(buf, sizeof(buf), f, ap));
    std::string s(n, '\0');
    if (n < sizeof(buf)) std::memcpy(s.data(), buf, n);
    else std::vsnprintf(s.data(), n + 1, f, again);
    va_end(again);
    va_end(ap);
    return s;
}

RegSet Both(const RegSet& a, const RegSet& b) {
    RegSet s;
    s.gpr = a.gpr & b.gpr;
    s.fpr = a.fpr & b.fpr;
    s.vr = a.vr & b.vr;
    s.cr = a.cr & b.cr;
    s.ctr = a.ctr && b.ctr;
    s.lr = a.lr && b.lr;
    s.ca = a.ca && b.ca;
    s.ov = a.ov && b.ov;
    s.so = a.so && b.so;
    return s;
}

RegSet Without(const RegSet& a, const RegSet& b) {
    RegSet s;
    s.gpr = a.gpr & ~b.gpr;
    s.fpr = a.fpr & ~b.fpr;
    s.vr = a.vr & ~b.vr;
    s.cr = a.cr & ~b.cr;
    s.ctr = a.ctr && !b.ctr;
    s.lr = a.lr && !b.lr;
    s.ca = a.ca && !b.ca;
    s.ov = a.ov && !b.ov;
    s.so = a.so && !b.so;
    return s;
}

void Add(RegSet& into, const RegSet& from) {
    into.gpr |= from.gpr;
    into.fpr |= from.fpr;
    into.vr |= from.vr;
    into.cr |= from.cr;
    into.ctr = into.ctr || from.ctr;
    into.lr = into.lr || from.lr;
    into.ca = into.ca || from.ca;
    into.ov = into.ov || from.ov;
    into.so = into.so || from.so;
}

void Merge(Sync& into, const Sync& from) {
    into.all = into.all || from.all;
    Add(into.dirty, from.dirty);
}

// PPC_SPILL: stores of registers that may differ from the context
void CodeGen::Line(std::string s) {
    static const std::string kSpill = "PPC_SPILL;";
    bool always = s.rfind("\t" + kSpill, 0) == 0 || s.rfind("\tif (true) {", 0) == 0;
    bool call = always && s.find("PPC_RELOAD;") != std::string::npos;
    bool every = sync_.all || !reachable_;
    const RegSet* touched = callee_ ? &summaries_.at(callee_).touched : hook_regs_;
    RegSet stored = touched ? Both(sync_.dirty, *touched) : sync_.dirty;
    if (keep_) stored = Both(stored, *keep_);
    if (!every && s.find(kSpill) != std::string::npos) {
        std::string stores = RegisterBlock(stored, true);
        if (!stores.empty()) stores.erase(0, 1);
        for (size_t at = s.find(kSpill); at != std::string::npos; at = s.find(kSpill, at + stores.size())) {
            size_t drop = stores.empty() && at + kSpill.size() < s.size() ? kSpill.size() + 1 : kSpill.size();
            s.replace(at, drop, stores);
        }
    }
    if (call && !conditional_) sync_ = {};
    if (touched && !conditional_) {
        sync_.dirty = Without(sync_.dirty, stored);
        if (callee_) sync_.dirty = Without(sync_.dirty, summaries_.at(callee_).written);
    }
    body_ += s;
    body_ += '\n';
}

void CodeGen::Leave(const std::string& line, const RegSet& keep) {
    if (!summarizing_) keep_ = &keep;
    Line(line);
    keep_ = nullptr;
}

void CodeGen::Reach(uint32_t label) {
    step_.jumps.push_back(label);
    if (reachable_) Merge(label_out_[label], sync_);
}

void CodeGen::EnterLabel(uint32_t label) {
    if (reachable_) Merge(label_out_[label], sync_);
    halves_.clear();
    auto in = label_in_.find(label);
    // unreached labels get every store
    sync_ = in != label_in_.end() ? in->second : Sync{!first_pass_, {}};
    // only loops take another pass
    if (auto out = label_out_.find(label); out != label_out_.end()) Merge(sync_, out->second);
    reachable_ = true;
    if (!summarizing_) return;
    Flow& flow = flows_[entry_];
    flow.labels[label] = flow.steps.size();
    flow.steps.emplace_back();
}

std::string CodeGen::R(uint32_t n) {
    used_.gpr.set(n);
    step_.read.gpr.set(n);
    return Fmt("r%u", n);
}
std::string CodeGen::Rw(uint32_t n) {
    used_.gpr.set(n);
    written_.gpr.set(n);
    step_.wrote.gpr.set(n);
    sync_.dirty.gpr.set(n);
    return Fmt("r%u", n);
}
std::string CodeGen::Ra0(uint32_t n) { return n ? R(n) : "0ull"; }
std::string CodeGen::F(uint32_t n) {
    used_.fpr.set(n);
    step_.read.fpr.set(n);
    return Fmt("f%u", n);
}
std::string CodeGen::Fw(uint32_t n) {
    used_.fpr.set(n);
    written_.fpr.set(n);
    step_.wrote.fpr.set(n);
    sync_.dirty.fpr.set(n);
    return Fmt("f%u", n);
}
std::string CodeGen::V(uint32_t n) {
    used_.vr.set(n);
    step_.read.vr.set(n);
    return Fmt("v%u", n);
}
std::string CodeGen::Vw(uint32_t n) {
    halves_.erase(n);
    used_.vr.set(n);
    written_.vr.set(n);
    step_.wrote.vr.set(n);
    sync_.dirty.vr.set(n);
    return Fmt("v%u", n);
}
std::string CodeGen::Cr(uint32_t n) {
    used_.cr.set(n);
    step_.read.cr.set(n);
    return Fmt("cr%u", n);
}
std::string CodeGen::Crw(uint32_t n) {
    used_.cr.set(n);
    written_.cr.set(n);
    step_.wrote.cr.set(n);
    sync_.dirty.cr.set(n);
    return Fmt("cr%u", n);
}
std::string CodeGen::CrBit(uint32_t bit) { return Cr(bit / 4) + "." + kCrBits[bit % 4]; }
// the field's other bits stay, so it is read too
std::string CodeGen::CrBitW(uint32_t bit) {
    Cr(bit / 4);
    return Crw(bit / 4) + "." + kCrBits[bit % 4];
}
std::string CodeGen::Ctr() {
    used_.ctr = true;
    step_.read.ctr = true;
    return "ctr";
}
std::string CodeGen::CtrW() {
    used_.ctr = true;
    written_.ctr = true;
    step_.wrote.ctr = true;
    sync_.dirty.ctr = true;
    return "ctr";
}
std::string CodeGen::Lr() {
    used_.lr = true;
    step_.read.lr = true;
    return "lr";
}
std::string CodeGen::LrW() {
    used_.lr = true;
    written_.lr = true;
    step_.wrote.lr = true;
    sync_.dirty.lr = true;
    return "lr";
}
std::string CodeGen::Ca() {
    used_.ca = true;
    step_.read.ca = true;
    return "xer_ca";
}
std::string CodeGen::CaW() {
    used_.ca = true;
    written_.ca = true;
    step_.wrote.ca = true;
    sync_.dirty.ca = true;
    return "xer_ca";
}
std::string CodeGen::So() {
    used_.so = true;
    step_.read.so = true;
    return "xer_so";
}
std::string CodeGen::SoW() {
    used_.so = true;
    written_.so = true;
    step_.wrote.so = true;
    sync_.dirty.so = true;
    return "xer_so";
}
std::string CodeGen::Ov() {
    used_.ov = true;
    step_.read.ov = true;
    return "xer_ov";
}
// overflow also sets SO
std::string CodeGen::OvW() {
    used_.ov = true;
    written_.ov = true;
    step_.wrote.ov = true;
    sync_.dirty.ov = true;
    So();
    SoW();
    return "xer_ov";
}

// Rc = 1: cr0 from the low 32 bits
void CodeGen::RecordCr0(const std::string& value) {
    Line(Fmt("\t%s = ppc_cmps(int64_t(int32_t(%s)), 0, %s);", Crw(0).c_str(), value.c_str(), So().c_str()));
}

std::string CodeGen::RegisterBlock(const RegSet& set, bool spill) const {
    std::string s;
    auto add = [&](const std::string& local, const std::string& field) {
        s += spill ? Fmt(" %s = %s;", field.c_str(), local.c_str()) : Fmt(" %s = %s;", local.c_str(), field.c_str());
    };
    for (uint32_t n = 0; n < 32; n++)
        if (set.gpr[n]) add(Fmt("r%u", n), Fmt("ctx.r[%u]", n));
    for (uint32_t n = 0; n < 32; n++)
        if (set.fpr[n]) add(Fmt("f%u", n), Fmt("ctx.f[%u]", n));
    for (uint32_t n = 0; n < 128; n++)
        if (set.vr[n]) add(Fmt("v%u", n), Fmt("ctx.v[%u]", n));
    for (uint32_t n = 0; n < 8; n++)
        if (set.cr[n]) add(Fmt("cr%u", n), Fmt("ctx.cr[%u]", n));
    if (set.ctr) add("ctr", "ctx.ctr");
    if (set.lr) add("lr", "ctx.lr");
    if (set.ca) add("xer_ca", "ctx.xer_ca");
    if (set.ov) add("xer_ov", "ctx.xer_ov");
    if (set.so) add("xer_so", "ctx.xer_so");
    return s;
}

std::string CodeGen::Declarations() const {
    std::string s;
    auto add = [&](const char* type, const std::string& local, const std::string& field) {
        s += Fmt("\t%s %s = %s;\n", type, local.c_str(), field.c_str());
    };
    for (uint32_t n = 0; n < 32; n++)
        if (used_.gpr[n]) add("uint64_t", Fmt("r%u", n), Fmt("ctx.r[%u]", n));
    for (uint32_t n = 0; n < 32; n++)
        if (used_.fpr[n]) add("double", Fmt("f%u", n), Fmt("ctx.f[%u]", n));
    for (uint32_t n = 0; n < 128; n++)
        if (used_.vr[n]) add("PPCVec", Fmt("v%u", n), Fmt("ctx.v[%u]", n));
    for (uint32_t n = 0; n < 8; n++)
        if (used_.cr[n]) add("PPCCr", Fmt("cr%u", n), Fmt("ctx.cr[%u]", n));
    if (used_.ctr) add("uint64_t", "ctr", "ctx.ctr");
    if (used_.lr) add("uint64_t", "lr", "ctx.lr");
    if (used_.ca) add("uint8_t", "xer_ca", "ctx.xer_ca");
    if (used_.ov) add("uint8_t", "xer_ov", "ctx.xer_ov");
    if (used_.so) add("uint8_t", "xer_so", "ctx.xer_so");
    for (uint32_t at : jumps_) s += Fmt("\tjmp_buf jump_%08X;\n", at);
    for (uint32_t at : half_loads_) s += Fmt("\tuint32_t ea_%08X;\n", at);
    return s;
}

void CodeGen::Unimpl(const Insn& i) {
    unimpl_[ppc::Name(i.op)]++;
    Line(Fmt("\tPPC_SPILL; ppc_trap(ctx, 0x%Xu, \"unimplemented: %s\");", i.addr, ppc::Name(i.op)));
}

// inside the body a goto, out of it a tail call
std::string CodeGen::Jump(uint32_t from, uint32_t to) {
    if (body_set_.count(to)) {
        labels_.insert(to);
        Reach(to);
        if (to <= from) return Fmt("{ PPC_BARRIER(); goto loc_%08X; }", to);
        return Fmt("goto loc_%08X;", to);
    }
    return TailCall(to);
}

// a module calls through the runtime, not the title's table
std::string CodeGen::CallPointer(const std::string& target) const {
    if (module_) return Fmt("ppc_icall(ctx, base, %s)", target.c_str());
    return Fmt("ppc_call(ctx, base, %s, 0x%Xu, %u)", target.c_str(), code_base_, code_words_);
}

std::string CodeGen::CallImport(uint32_t slot) const {
    return Fmt(module_ ? "PPCModuleImports[%u](ctx, base)" : "ppc_import(ctx, base, %u)", slot);
}

std::string CodeGen::TailCall(uint32_t to) {
    auto f = an_.functions.find(to);
    bool known = f != an_.functions.end() && f->second.kind != Kind::Import;
    step_.tails.push_back(known ? to : 0);
    if (known) callees_.push_back(to);
    else unknown_calls_ = true;
    if (f == an_.functions.end())
        return Fmt("{ PPC_SPILL; ppc_icall(ctx, base, 0x%Xu); return; }", to);
    if (f->second.kind == Kind::Import)
        return Fmt("{ PPC_SPILL; %s; return; }", CallImport(import_slots_.at(to)).c_str());
    return Fmt("{ PPC_SPILL; [[clang::musttail]] return %s(ctx, base); }", Sub(to).c_str());
}

// BO: 0x10 no condition, 0x08 value, 0x04 no counter, 0x02 on zero
std::string CodeGen::BranchCond(const Insn& i) {
    uint32_t bo = i.Bo();
    std::string c;
    if (!(bo & 0x04)) c = Fmt("uint32_t(--%s) %s 0", CtrW().c_str(), bo & 0x02 ? "==" : "!=");
    if (!(bo & 0x10)) {
        if (!c.empty()) c += " && ";
        c += (bo & 0x08 ? "" : "!") + CrBit(i.Bi());
    }
    return c.empty() ? "true" : c;
}

void CodeGen::EmitCall(const Insn& i, uint32_t target) {
    auto f = an_.functions.find(target);
    if (f != an_.functions.end() && IsHelper(f->second.kind)) {
        EmitHelper(target, false);
        return;
    }
    Line(Fmt("\t%s = 0x%Xull;", LrW().c_str(), i.addr + 4));
    step_.at = i.addr;
    step_.callee = target;
    step_.call = Step::Call::Any;
    auto jmp = an_.cfg.symbols.find("Crt_SetJmp");
    if (jmp != an_.cfg.symbols.end() && jmp->second == target) {
        // guest longjmp restores the context; clang's builtin loses frames
        jumps_.insert(i.addr);
        callees_.push_back(target);
        Line(Fmt("\tPPC_SPILL; ppc_jump_mark(uint32_t(ctx.r[3]), &jump_%08X); %s(ctx, base); "
                 "setjmp(jump_%08X); PPC_RELOAD;",
                 i.addr, Sub(target).c_str(), i.addr));
    } else if (f == an_.functions.end()) {
        unknown_calls_ = true;
        Leave(Fmt("\tPPC_SPILL; ppc_icall(ctx, base, 0x%Xu); PPC_RELOAD;", target), Arguments(0, i.addr));
    } else if (f->second.kind == Kind::Import) {
        unknown_calls_ = true;
        std::string call = CallImport(import_slots_.at(target));
        Leave(Fmt("\tPPC_SPILL; %s; PPC_RELOAD;", call.c_str()), Arguments(0, i.addr));
    } else {
        callees_.push_back(target);
        if (!Exact(target) || sync_.all || !reachable_) {
            Leave(Fmt("\tPPC_SPILL; %s(ctx, base); PPC_RELOAD;", Sub(target).c_str()), Arguments(target, i.addr));
            return;
        }
        reloads_.insert(target);
        exact_called_.insert(target);
        callee_ = target;
        const char* body = local_.count(target) ? "local_" : "__imp__";
        Leave(Fmt("\tPPC_SPILL; %s%s(ctx, base); PPC_RELOAD_%08X;", body, Sub(target).c_str(), target),
              Arguments(target, i.addr));
        callee_ = 0;
    }
}

// helpers run inline: called from nearly every prologue
void CodeGen::EmitHelper(uint32_t entry, bool tail) {
    for (uint32_t a = entry;; a += 4) {
        Insn h = an_.At(a);
        if (h.op == Op::bclr) break;
        Line("\t// " + ppc::Text(h));
        EmitInsn(h);
    }
    if (tail) {
        step_.returns = true;
        Leave("\tPPC_SPILL; return;", Results(entry_));
    }
}

// jump tables become a switch, other bcctr a table jump
void CodeGen::EmitIndirect(const Insn& i) {
    auto jt = an_.jump_tables.find(i.addr);
    unknown_calls_ = true;
    if (jt == an_.jump_tables.end()) {
        step_.leaves = an_.unresolved.count(i.addr) != 0;
        step_.tails.push_back(0);
        Line(Fmt("\tPPC_SPILL; [[clang::musttail]] return ppc_jump_ctr(ctx, base);"));
        return;
    }
    Line(Fmt("\tswitch (uint32_t(%s)) {", Ctr().c_str()));
    std::set<uint32_t> done;
    for (uint32_t t : jt->second.targets)
        if (done.insert(t).second) Leave(Fmt("\tcase 0x%Xu: %s", t, Jump(i.addr, t).c_str()), TailArguments(t));
    Line("\tdefault: PPC_SPILL; [[clang::musttail]] return ppc_jump_ctr(ctx, base);");
    Line("\t}");
}

void CodeGen::EmitPointerCall(const Insn& i, const std::string& cond, const char* before, const std::string& target) {
    step_.at = i.addr;
    step_.call = Step::Call::Any;
    step_.skips = cond != "true";
    std::string lr = LrW();
    if (step_.skips) step_.wrote.lr = false;
    Leave(Fmt("\tif (%s) { %s%s = 0x%Xull; PPC_SPILL; %s; PPC_RELOAD; }", cond.c_str(), before, lr.c_str(), i.addr + 4,
              CallPointer(target).c_str()),
          Arguments(0, i.addr));
}

bool CodeGen::EmitBranch(const Insn& i) {
    switch (i.op) {
        case Op::b: {
            auto f = an_.functions.find(i.Target());
            bool helper = f != an_.functions.end() && IsHelper(f->second.kind);
            if (i.Link()) EmitCall(i, i.Target());
            else if (helper) EmitHelper(i.Target(), true);
            else Leave("\t" + Jump(i.addr, i.Target()), TailArguments(i.Target()));
            return true;
        }
        case Op::bc: {
            std::string c = BranchCond(i);
            if (i.Link()) {
                Line(Fmt("\tif (%s) {", c.c_str()));
                conditional_ = true;
                EmitCall(i, i.Target());
                conditional_ = false;
                step_.wrote.lr = false;
                step_.skips = true;
                Line("\t}");
            } else {
                std::string jump = Jump(i.addr, i.Target());
                Leave(Fmt("\tif (%s) %s", c.c_str(), jump.c_str()), TailArguments(i.Target()));
            }
            return true;
        }
        case Op::bclr: {
            std::string c = BranchCond(i);
            if (i.Link()) {
                unknown_calls_ = true;
                EmitPointerCall(i, c, Fmt("uint32_t t = uint32_t(%s); ", Lr().c_str()).c_str(), "t");
            } else if (to_context_) {
                unknown_calls_ = true;
                step_.tails.push_back(0);
                Line(Fmt("\tif (%s) { PPC_SPILL; ppc_resume(ctx, base); return; }", c.c_str()));
            } else {
                step_.returns = true;
                Leave(Fmt("\tif (%s) { PPC_SPILL; return; }", c.c_str()), Results(entry_));
            }
            return true;
        }
        case Op::bcctr: {
            std::string c = BranchCond(i);
            if (!Always(i.Bo()) || i.Link()) unknown_calls_ = true;
            if (i.Link()) {
                EmitPointerCall(i, c, "", "uint32_t(" + Ctr() + ")");
            } else if (Always(i.Bo())) {
                EmitIndirect(i);
            } else {
                step_.tails.push_back(0);
                Line(Fmt("\tif (%s) { PPC_SPILL; [[clang::musttail]] return ppc_jump_ctr(ctx, base); }", c.c_str()));
            }
            return true;
        }
        default:
            return false;
    }
}

void CodeGen::EmitInsn(const Insn& i) {
    insn_count_++;
    bool known = EmitBranch(i) || EmitArith(i) || EmitLogical(i) || EmitRotate(i) || EmitCompare(i) ||
                 EmitLoadStore(i) || EmitSystem(i) || EmitFloat(i) || EmitVector(i);
    if (!known) Unimpl(i);
    std::string_view name = ppc::Name(i.op);
    if (name.starts_with("st") || name.starts_with("dcbz") || name.starts_with("b")) halves_.clear();
    // a register that cancels itself out was not read
    if (i.op == Op::or_ && i.Rt() == i.Rb() && i.Rt() == i.Ra()) step_ = {};  // a nop
    if (i.op == Op::xor_ && i.Rt() == i.Rb()) step_.read.gpr.reset(i.Rt());
    if (i.op == Op::subfe && i.Ra() == i.Rb()) step_.read.gpr.reset(i.Ra());
    if (i.op == Op::vxor && i.Ra() == i.Rb()) step_.read.vr.reset(i.Ra());
    if (i.op == Op::vxor128 && i.Va128() == i.Vb128()) step_.read.vr.reset(i.Va128());
    if (HomesArgument(i)) std::swap(step_.homed.gpr, step_.read.gpr);
    step_.runs_on = !EndsPath(i) || i.op == Op::tw || i.op == Op::twi;
    EndStep();
}

// bodies running off their end continue at the next address
void CodeGen::EmitFallthrough(uint32_t next) {
    if (body_set_.count(next)) {
        labels_.insert(next);
        Reach(next);
        Line(Fmt("\tgoto loc_%08X;", next));
        reachable_ = false;
    } else if (an_.functions.count(next)) {
        Leave("\t" + TailCall(next), TailArguments(next));
        reachable_ = false;
    } else {
        Line(Fmt("\tPPC_SPILL; ppc_trap(ctx, 0x%Xu, \"ran off the decoded code\");", next));
    }
}

void CodeGen::CollectLabels(const std::vector<uint32_t>& body) {
    for (size_t k = 0; k < body.size(); k++) {
        uint32_t va = body[k];
        Insn i = an_.At(va);
        bool next_in_order = k + 1 < body.size() && body[k + 1] == va + 4;
        if (!EndsPath(i) && !next_in_order && body_set_.count(va + 4)) labels_.insert(va + 4);
        if ((i.op == Op::b || i.op == Op::bc) && !i.Link() && body_set_.count(i.Target())) labels_.insert(i.Target());
        auto jt = an_.jump_tables.find(va);
        if (jt != an_.jump_tables.end())
            for (uint32_t t : jt->second.targets)
                if (body_set_.count(t)) labels_.insert(t);
    }
    for (auto& [at, hook] : an_.cfg.hooks)
        for (auto* x : {&hook.on_true, &hook.on_false})
            if (body_set_.count(at) && x->set && !x->ret) labels_.insert(x->to);
}

void CodeGen::EmitBody(const std::vector<uint32_t>& body) {
    for (size_t k = 0; k < body.size(); k++) {
        uint32_t va = body[k];
        if (labels_.count(va)) {
            Line(Fmt("loc_%08X:", va));
            EnterLabel(va);
        }
        EmitHooks(va, false);
        Insn i = an_.At(va);
        Line(Fmt("\t// %08X ", va) + ppc::Text(i));
        EmitInsn(i);
        EmitHooks(va, true);
        bool next_in_order = k + 1 < body.size() && body[k + 1] == va + 4;
        if (!EndsPath(i) && !next_in_order) {
            EmitFallthrough(va + 4);
            step_.runs_on = false;
            EndStep();
        }
        bool trap = i.op == Op::tw || i.op == Op::twi;
        if (EndsPath(i) && !trap) reachable_ = false;
    }
}

void CodeGen::EmitPass(const std::vector<uint32_t>& body, bool entry_first) {
    used_ = {};
    written_ = {};
    sync_ = {};
    reachable_ = true;
    step_ = {};
    label_out_.clear();
    body_.clear();
    jumps_.clear();
    halves_.clear();
    half_loads_.clear();
    unknown_calls_ = false;
    callees_.clear();
    reloads_.clear();
    if (!resume_at_.empty()) {
        for (uint32_t at : resume_at_) Reach(at);
        reachable_ = false;
    } else if (!entry_first) {
        Reach(entry_);
        reachable_ = false;
    }
    if (!step_.jumps.empty()) {
        step_.runs_on = false;
        EndStep();
    }
    if (body.empty()) Line(Fmt("\tppc_trap(ctx, 0x%Xu, \"function was not decoded\");", entry_));
    EmitBody(body);
}

// catch exits and longjmp load r1 from a context
bool CodeGen::LoadsContext() const {
    for (uint32_t va : body_set_) {
        Insn i = an_.At(va);
        if ((i.op == Op::ld || i.op == Op::lwz) && i.Rt() == 1 && i.Ra() != 1) return true;
    }
    return false;
}

bool CodeGen::BeginFunction(uint32_t entry) {
    entry_ = entry;
    labels_.clear();
    label_in_.clear();
    const std::vector<uint32_t>& body = an_.Body(entry);
    body_set_ = std::set<uint32_t>(body.begin(), body.end());
    CollectLabels(body);
    labels_.insert(resume_at_.begin(), resume_at_.end());
    to_context_ = LoadsContext();
    // empty: a switch's impossible case leads to padding
    bool entry_first = body.empty() || body.front() == entry;
    if (!entry_first) labels_.insert(entry);
    return entry_first;
}

const Summary* CodeGen::Exact(uint32_t target) const {
    if (summarizing_) return nullptr;
    auto s = summaries_.find(target);
    return s != summaries_.end() && !s->second.all ? &s->second : nullptr;
}

void CodeGen::Summarize(const std::vector<uint32_t>& funcs) {
    size_t insn_count = insn_count_;
    std::map<std::string, size_t> unimpl = unimpl_;
    summarizing_ = true;
    for (uint32_t f : funcs) summaries_[f].all = true;
    for (uint32_t f : funcs) {
        if (an_.functions.at(f).kind == Kind::Import) continue;
        first_pass_ = true;
        EmitPass(an_.Body(f), BeginFunction(f));
        if (!Replaced(f)) summaries_[f] = {unknown_calls_, used_, written_, callees_};
    }
    summarizing_ = false;
    insn_count_ = insn_count;
    unimpl_ = unimpl;
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t f : funcs) {
            Summary& s = summaries_.at(f);
            if (s.all) continue;
            for (uint32_t c : s.callees) {
                const Summary* callee = Exact(c);
                if (!callee) {
                    s.all = changed = true;
                    break;
                }
                RegSet touched = s.touched;
                RegSet written = s.written;
                Add(s.touched, callee->touched);
                Add(s.written, callee->written);
                changed = changed || !(touched == s.touched) || !(written == s.written);
            }
        }
    }
    FindNeeded(funcs);
}

std::string CodeGen::EmitFunction(uint32_t entry) {
    constexpr int kMaxPasses = 64;
    const std::vector<uint32_t>& body = an_.Body(entry);
    bool entry_first = BeginFunction(entry);
    // repeated until label registers settle
    size_t insn_count = insn_count_;
    std::map<std::string, size_t> unimpl = unimpl_;
    for (int pass = 0;; pass++) {
        insn_count_ = insn_count;
        unimpl_ = unimpl;
        first_pass_ = pass == 0;
        EmitPass(body, entry_first);
        if (label_out_ == label_in_) break;
        label_in_ = std::move(label_out_);
        if (pass < kMaxPasses) continue;
        for (auto& [label, sync] : label_in_) sync.all = true;
        EmitPass(body, entry_first);
        break;
    }
    std::string out = Fmt("#define PPC_SPILL%s\n#define PPC_RELOAD%s\n", RegisterBlock(written_, true).c_str(),
                          RegisterBlock(used_, false).c_str());
    for (uint32_t c : reloads_) {
        std::string loads = RegisterBlock(Both(summaries_.at(c).written, used_), false);
        out += Fmt("#define PPC_RELOAD_%08X%s\n", c, loads.c_str());
    }
    std::string name = Sub(entry);
    // huge functions take clang minutes to optimise
    constexpr size_t kMaxOptimisedLabels = 1500;
    const char* kind = labels_.size() > kMaxOptimisedLabels ? "PPC_UNOPTIMISED_FUNC" : "PPC_FUNC";
    bool resume = !resume_at_.empty();
    out += Fmt("%s(%s%s) {\n", kind, resume ? "resume_" : "__imp__", name.c_str());
    out += Declarations();
    if (resume) {
        out += "\tswitch (uint32_t(ctx.ctr)) {\n";
        for (uint32_t at : resume_at_) out += Fmt("\tcase 0x%Xu: goto loc_%08X;\n", at, at);
        out += "\tdefault: ppc_trap(ctx, uint32_t(ctx.ctr), \"entered where no exception goes on\");\n\t}\n";
    } else if (!entry_first) {
        out += Fmt("\tgoto loc_%08X;\n", entry);
    }
    out += body_;
    out += "}\n#undef PPC_SPILL\n#undef PPC_RELOAD\n";
    for (uint32_t c : reloads_) out += Fmt("#undef PPC_RELOAD_%08X\n", c);
    if (resume) return out + "\n";
    if (an_.cfg.trace.count(entry))
        out += Fmt("PPC_TRACED_FUNC(%s, __imp__%s, 0x%Xu)\n\n", name.c_str(), name.c_str(), entry);
    else
        out += Fmt("PPC_WEAK_FUNC(%s, __imp__%s)\n\n", name.c_str(), name.c_str());
    return out;
}

// Code labels named by the handler's tables or a catch block
std::vector<uint32_t> CodeGen::ResumePoints(uint32_t entry) const {
    const Function& f = an_.functions.at(entry);
    if (module_ || !f.handler || f.kind != Kind::Code) return {};
    std::vector<uint32_t> points;
    for (uint32_t va : an_.Body(entry))
        if (va != entry && an_.data_labels.count(va)) points.push_back(va);
    return points;
}

// The function again, entered at its resume points
std::string CodeGen::EmitResume(uint32_t entry) {
    resume_at_ = ResumePoints(entry);
    if (resume_at_.empty()) return "";
    for (uint32_t at : resume_at_) resume_points_.emplace(at, entry);
    size_t insn_count = insn_count_;
    std::map<std::string, size_t> unimpl = unimpl_;
    std::string out = EmitFunction(entry);
    insn_count_ = insn_count;
    unimpl_ = unimpl;
    resume_at_.clear();
    return out;
}

// short functions may be copied into other partitions
bool CodeGen::SmallBody(uint32_t entry) const {
    constexpr size_t kMaxInsns = 64;
    return Exact(entry) && an_.Body(entry).size() <= kMaxInsns;
}

std::string CodeGen::EmitLocalCopy(uint32_t entry) {
    size_t insn_count = insn_count_;
    std::map<std::string, size_t> unimpl = unimpl_;
    std::string out = EmitFunction(entry);
    insn_count_ = insn_count;
    unimpl_ = unimpl;
    std::string name = Sub(entry);
    std::string head = Fmt("PPC_FUNC(__imp__%s) {", name.c_str());
    out.replace(out.find(head), head.size(),
                Fmt("static void local_%s(PPCContext& __restrict ctx, uint8_t* base) {", name.c_str()));
    out.erase(out.find(Fmt("PPC_WEAK_FUNC(%s,", name.c_str())));
    return out + "\n";
}

std::string CodeGen::EmitImport(uint32_t entry, uint32_t slot) {
    std::string name = Sub(entry);
    std::string out = Fmt("PPC_FUNC(__imp__%s) { %s; }\n", name.c_str(), CallImport(slot).c_str());
    out += Fmt("PPC_WEAK_FUNC(%s, __imp__%s)\n\n", name.c_str(), name.c_str());
    return out;
}
