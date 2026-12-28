#include "codegen.h"

// registers nobody reads again are not stored at calls
// only pointer calls rely on the calling convention

namespace {

RegSet Registers(std::initializer_list<std::pair<uint32_t, uint32_t>> gpr,
                 std::initializer_list<std::pair<uint32_t, uint32_t>> fpr,
                 std::initializer_list<std::pair<uint32_t, uint32_t>> vr) {
    RegSet s;
    for (auto [first, last] : gpr)
        for (uint32_t n = first; n <= last; n++) s.gpr.set(n);
    for (auto [first, last] : fpr)
        for (uint32_t n = first; n <= last; n++) s.fpr.set(n);
    for (auto [first, last] : vr)
        for (uint32_t n = first; n <= last; n++) s.vr.set(n);
    return s;
}

// callers get these back as they were
RegSet Preserved() {
    RegSet s = Registers({{1, 2}, {13, 31}}, {{14, 31}}, {{14, 31}, {64, 127}});
    for (uint32_t n = 2; n <= 4; n++) s.cr.set(n);
    return s;
}

RegSet Everything() {
    RegSet s;
    s.gpr.set();
    s.fpr.set();
    s.vr.set();
    s.cr.set();
    s.ctr = s.lr = s.ca = s.ov = s.so = true;
    return s;
}

const RegSet kPreserved = Preserved();
const RegSet kEverything = Everything();
const RegSet kArguments = Registers({{3, 10}}, {{1, 13}}, {{1, 13}});
const RegSet kResults = Registers({{3, 4}}, {{1, 1}}, {{1, 1}});

void Add(Needed& into, const Needed& from) {
    ::Add(into.sure, from.sure);
    ::Add(into.guess, from.guess);
    ::Add(into.through, from.through);
}

}  // namespace

bool CodeGen::Replaced(uint32_t target) const {
    return an_.cfg.trace.count(target) || an_.cfg.overridden.count(target);
}

// joins the step before unless that ends in a call or jump
void CodeGen::EndStep() {
    Step step = std::move(step_);
    step_ = {};
    if (!summarizing_) return;
    std::vector<Step>& steps = flows_[entry_].steps;
    auto open = [](const Step& s) {
        return s.call == Step::Call::None && !s.returns && !s.leaves && s.runs_on && s.jumps.empty() && s.tails.empty();
    };
    if (steps.empty() || !open(steps.back())) {
        steps.push_back(std::move(step));
        return;
    }
    Step& last = steps.back();
    Add(step.read = Without(step.read, last.wrote), last.read);
    Add(step.homed = Without(step.homed, last.wrote), last.homed);
    Add(step.wrote, last.wrote);
    last = std::move(step);
}

Needed CodeGen::AfterStep(Flow& flow, size_t k) {
    const Step& step = flow.steps[k];
    Needed after;
    if (step.leaves) after = {{}, kEverything, kEverything};
    if (step.runs_on && k + 1 < flow.steps.size()) Add(after, flow.steps[k + 1].in);
    for (uint32_t label : step.jumps) Add(after, flow.steps[flow.labels.at(label)].in);
    if (step.returns) after.through = kEverything;
    for (uint32_t t : step.tails) {
        auto to = flows_.find(t);
        bool known = to != flows_.end() && !Replaced(t);
        if (to != flows_.end()) Add(after, to->second.in);
        if (!known) Add(after, Needed{{}, kArguments, kPreserved});
        // it returns to this function's caller
        RegSet& results = known ? to->second.results : any_results_;
        RegSet before = results;
        Add(results, flow.results);
        needed_grew_ = needed_grew_ || !(before == results);
    }
    return after;
}

// flow is the caller's
Needed CodeGen::BeforeCall(const Flow& flow, const Step& step, const Needed& after) {
    if (step.call == Step::Call::Hook) return {kEverything, {}, after.through};
    RegSet used = after.sure;
    Add(used, Both(after.guess, kResults));
    Add(used, Both(after.through, flow.results));
    auto callee = flows_.find(step.callee);
    bool known = callee != flows_.end() && !Replaced(step.callee);
    // host functions keep to the calling convention
    if (known || !step.callee) {
        RegSet& results = known ? callee->second.results : any_results_;
        RegSet before = results;
        Add(results, used);
        needed_grew_ = needed_grew_ || !(before == results);
    }
    Needed need;
    if (callee != flows_.end()) need = callee->second.in;
    if (!known) {
        Add(need.guess, kArguments);
        Add(need.through, kPreserved);
    }
    // what the callee may leave alone is needed before the call
    Add(need.sure, Both(after.sure, need.through));
    Add(need.guess, Both(after.guess, need.through));
    need.through = Both(after.through, need.through);
    return need;
}

void CodeGen::FollowBack(Flow& flow) {
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t k = flow.steps.size(); k-- > 0;) {
            Step& step = flow.steps[k];
            Needed after = AfterStep(flow, k);
            Needed in = after;
            if (step.call != Step::Call::None) {
                in = BeforeCall(flow, step, after);
                if (step.skips) Add(in, after);
            }
            in = {Without(in.sure, step.wrote), Without(in.guess, step.wrote), Without(in.through, step.wrote)};
            Add(in.sure, step.read);
            Add(in.guess, step.homed);
            if (in == step.in) continue;
            step.in = in;
            changed = true;
        }
    }
    if (flow.steps.empty() || flow.in == flow.steps[0].in) return;
    flow.in = flow.steps[0].in;
    needed_grew_ = true;
}

// needs spread between callers and callees until stable
void CodeGen::FindNeeded(const std::vector<uint32_t>& funcs) {
    do {
        needed_grew_ = false;
        for (auto f = funcs.rbegin(); f != funcs.rend(); ++f)
            if (auto flow = flows_.find(*f); flow != flows_.end()) FollowBack(flow->second);
    } while (needed_grew_);
    for (auto& [entry, flow] : flows_) {
        RegSet results = Results(entry);
        for (size_t k = 0; k < flow.steps.size(); k++) {
            if (flow.steps[k].call == Step::Call::None) continue;
            Needed after = AfterStep(flow, k);
            RegSet& used = after_call_[flow.steps[k].at];
            used = after.sure;
            // a call may leave an argument register alone
            if (flows_.count(flow.steps[k].callee)) Add(used, after.guess);
            Add(used, Both(after.through, results));
        }
    }
    for (auto& [entry, flow] : flows_) flow.steps = {};
}

// left in the context at the return
RegSet CodeGen::Results(uint32_t entry) const {
    auto flow = flows_.find(entry);
    if (summarizing_ || Replaced(entry) || flow == flows_.end()) return kEverything;
    RegSet s = kPreserved;
    Add(s, kResults);
    Add(s, any_results_);
    Add(s, flow->second.results);
    return s;
}

// needed in the context for this call, callee 0 if unknown
RegSet CodeGen::Arguments(uint32_t callee, uint32_t at) const {
    auto after = after_call_.find(at);
    if (summarizing_ || Replaced(callee) || after == after_call_.end()) return kEverything;
    RegSet s = kPreserved;
    Add(s, after->second);
    auto flow = flows_.find(callee);
    if (flow == flows_.end()) {
        Add(s, kArguments);
        s.lr = true;
        return s;
    }
    Add(s, flow->second.in.sure);
    Add(s, flow->second.in.guess);
    return s;
}

// same for a tail jump
RegSet CodeGen::TailArguments(uint32_t to) const {
    auto flow = flows_.find(to);
    if (Replaced(to) || flow == flows_.end()) return kEverything;
    RegSet s = Results(entry_);
    Add(s, flow->second.in.sure);
    Add(s, flow->second.in.guess);
    return s;
}
