// Render thread: runs one frame behind the title
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include <immintrin.h>

#include "app/app.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/capture.h"
#include "gpu/memexport.h"
#include "gpu/render_hooks.h"
#include "gpu/volumes.h"
#include "gpu/xenos_format.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

constexpr size_t kConstBytes = 512 * 16;
constexpr size_t kBoolBytes = 8 * 4;
constexpr size_t kLoopBytes = 32 * 4;
constexpr size_t kFetchBytes = 32 * 6 * 4;

constexpr uint64_t kNotEnded = UINT64_MAX;
// a leaving renderer answers queries within this
constexpr std::chrono::seconds kAnswerWait{1};
constexpr uint32_t kAllSeen = 1u << 24;
// queries polled this many presents later are waited for
constexpr uint64_t kLateAge = 3;
constexpr std::chrono::milliseconds kLateWait{100};

enum : uint32_t { kRegs, kConsts, kBools, kLoops, kFetch, kBankCount };
constexpr uint32_t kRegBytes = sizeof(State::regs);
constexpr uint32_t kBankBytes[kBankCount] = {kRegBytes, kConstBytes, kBoolBytes, kLoopBytes, kFetchBytes};
constexpr uint32_t kBankAt[kBankCount] = {0, kRegBytes, kRegBytes + kConstBytes, kRegBytes + kConstBytes + kBoolBytes,
                                          kRegBytes + kConstBytes + kBoolBytes + kLoopBytes};
constexpr uint32_t kBankTotal = kBankAt[kFetch] + kFetchBytes;
constexpr uint32_t kBlock = 32;
static_assert(kBankTotal <= UINT16_MAX && kBoolBytes % kBlock == 0 && kRegBytes == 128 * kBlock);
static_assert(kConstBytes == 256 * kBlock && kFetchBytes <= 64 * kBlock);
static_assert(std::is_trivially_copyable_v<State>);

constexpr uint64_t kNoConstants[4] = {};
constexpr uint64_t kNoFetches[1] = {};
constexpr uint32_t kFetchConstBytes = 6 * 4;

struct Change {
    uint16_t at;
    uint8_t bytes[kBlock];
};

// draws go in batches, other commands at once
constexpr size_t kWakeBatch = 32;
constexpr size_t kRunBatch = 32;
constexpr size_t kBatchDraws = 2048;
constexpr uint32_t kSpins = 4096;
constexpr uint32_t kJoinedIndices = 1 << 14;

enum class Op { Draw, Clear, Resolve, Copy, Present, BeginQuery, EndQuery, Poll, Signal, Job, Hook };

struct Command {
    Op op = Op::Draw;
    uint64_t seq = 0;
    StateRest state;
    bool rest_same = false;
    uint32_t banks = 0;
    std::vector<Change> changes;
    DrawArgs draw;
    std::vector<StreamFetch> streams;
    std::vector<uint8_t> data;  // indices, then each stream's vertices; Hook: its floats
    bool held = false;          // its buffers held read only until it runs, in place of a copy
    ResolveArgs resolve;
    CopyArgs copy;
    uint32_t flags = 0;
    float color[4] = {};
    float z = 1;
    uint32_t stencil = 0;
    Rect rect{};
    bool has_rect = false;
    uint32_t front[6] = {};
    bool capture = false;  // Present: the renderer saves the frame after it
    uint32_t query = 0;
    uint64_t ended = 0;
    bool wait = false;
    uint32_t id = 0;     // Hook
    uint32_t* where = nullptr;
    uint32_t value = 0;
    std::function<void(Backend&, uint64_t)> job;
};

const uint8_t* Bank(const State& s, uint32_t b) {
    const uint8_t* regs = reinterpret_cast<const uint8_t*>(s.regs);
    const uint8_t* from[kBankCount] = {regs, s.consts, s.bools, s.loops, s.fetch};
    return from[b];
}

class Banks {
public:
    // only blocks that differ from the last recorded
    void Record(const State& s, Command& c, const uint64_t (&consts)[4], const uint64_t (&fetches)[1]) {
        const StateRest& rest = s;
        c.rest_same = have_rest_ && std::memcmp(&rest_, &rest, sizeof(StateRest)) == 0;
        if (c.rest_same) {
            c.state.vs = s.vs;
        } else {
            c.state = s;
            std::memcpy(&rest_, &rest, sizeof(StateRest));
            have_rest_ = true;
        }
        c.banks |= 1u << kRegs;
        const uint64_t(&regs)[2] = &s == last_ ? s.changed_regs : s.kept_regs;
        last_ = &s;
        TakeBlocks(Bank(s, kRegs), kBankAt[kRegs], regs, c);
        for (uint32_t b = kConsts; b < kBankCount; b++) {
            const uint8_t* from = Bank(s, b);
            if (!from) continue;
            c.banks |= 1u << b;
            if (b == kConsts) {
                TakeBlocks(from, kBankAt[b], consts, c);
                continue;
            }
            if (b == kFetch) {
                TakeBlocks(from, kBankAt[b], fetches, c);
                continue;
            }
            if (std::memcmp(from, bytes_ + kBankAt[b], kBankBytes[b]) == 0) continue;
            for (uint32_t i = 0; i < kBankBytes[b]; i += kBlock) Take(from + i, kBankAt[b] + i, c);
        }
    }
    void Apply(const Command& c, State& s) {
        uint8_t* regs = reinterpret_cast<uint8_t*>(s.regs);
        for (const Change& ch : c.changes) {
            dirty_[ch.at / kBlock / 64] |= 1ull << (ch.at / kBlock % 64);
            std::memcpy(bytes_ + ch.at, ch.bytes, kBlock);
            if (ch.at < sizeof(s.regs)) std::memcpy(regs + ch.at, ch.bytes, kBlock);
        }
        if (!c.rest_same) static_cast<StateRest&>(s) = c.state;
        const uint8_t** to[kBankCount] = {nullptr, &s.consts, &s.bools, &s.loops, &s.fetch};
        for (uint32_t b = kConsts; b < kBankCount; b++) {
            bool carried = c.banks >> b & 1;
            *to[b] = carried ? bytes_ + kBankAt[b] : nullptr;
        }
    }

    bool Dirty(uint32_t first, uint32_t count) const {
        for (uint32_t b = first; b < first + count; b++)
            if (dirty_[b / 64] >> (b % 64) & 1) return true;
        return false;
    }
    void Clean(uint32_t first, uint32_t count) {
        for (uint32_t b = first; b < first + count; b++) dirty_[b / 64] &= ~(1ull << (b % 64));
    }
    bool DirtyConsts(const uint64_t (&read)[4]) const {
        constexpr uint32_t first = kBankAt[kConsts] / kBlock;
        static_assert(first % 64 == 0);
        for (uint32_t w = 0; w < 4; w++)
            if (dirty_[first / 64 + w] & read[w]) return true;
        return false;
    }
    void CleanConsts() {
        for (uint32_t w = 0; w < 4; w++) dirty_[kBankAt[kConsts] / kBlock / 64 + w] = 0;
    }

private:
    uint64_t dirty_[(kBankTotal / kBlock + 63) / 64];
    template <size_t N>
    void TakeBlocks(const uint8_t* from, uint32_t bank_at, const uint64_t (&mask)[N], Command& c) {
        for (uint32_t w = 0; w < N; w++) {
            // one compare first
            uint32_t span = w * 64 * kBlock;
            if (mask[w] == ~0ull && std::memcmp(from + span, bytes_ + bank_at + span, 64 * kBlock) == 0) continue;
            for (uint64_t m = mask[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                Take(from + at, bank_at + at, c);
            }
        }
    }
    void Take(const uint8_t* from, uint32_t at, Command& c) {
        uint8_t* last = bytes_ + at;
        if (std::memcmp(from, last, kBlock) == 0) return;
        std::memcpy(last, from, kBlock);
        Change& ch = c.changes.emplace_back();
        ch.at = uint16_t(at);
        std::memcpy(ch.bytes, last, kBlock);
    }

    alignas(64) uint8_t bytes_[kBankTotal] = {};
    const State* last_ = nullptr;
    StateRest rest_;
    bool have_rest_ = false;

public:
    Banks() { std::fill(std::begin(dirty_), std::end(dirty_), ~0ull); }
};

void AddFetchBlocks(const ShaderInfo& info, uint64_t& blocks) {
    for (const TextureBinding& t : info.textures) {
        uint32_t first = t.fetch * kFetchConstBytes;
        for (uint32_t b = first / kBlock; b <= (first + kFetchConstBytes - 1) / kBlock; b++) blocks |= 1ull << b;
    }
}

uint32_t SwapIndex32(uint32_t v, xenos::Endian e) {
    switch (e) {
        case xenos::Endian::Swap8In16: return (v & 0xFF00FF00u) >> 8 | (v & 0x00FF00FFu) << 8;
        case xenos::Endian::Swap8In32: return __builtin_bswap32(v);
        case xenos::Endian::Swap16In32: return v >> 16 | v << 16;
        default: return v;
    }
}

bool VertexRange(const DrawArgs& a, int64_t& low, int64_t& high) {
    if (!a.indices) {
        low = a.start;
        high = int64_t(a.start) + a.count;
        return a.count != 0;
    }
    uint32_t min = UINT32_MAX;
    uint32_t max = 0;
    auto take = [&](uint32_t v) {
        if (v == 0xFFFF || v == 0xFFFFFFFF) return;
        min = std::min(min, v);
        max = std::max(max, v);
    };
    xenos::Endian e = xenos::Endian(a.index_endian);
    if (a.index32) {
        for (uint32_t i = 0; i < a.count; i++) {
            uint32_t v;
            std::memcpy(&v, a.indices + i * 4, 4);
            take(SwapIndex32(v, e));
        }
    } else {
        // only 8in16 keeps a 16-bit index; cuts never lower the min
        bool swap = e == xenos::Endian::Swap8In16;
        uint16_t lo = 0xFFFF;
        uint16_t hi = 0;
        for (uint32_t i = 0; i < a.count; i++) {
            uint16_t v;
            std::memcpy(&v, a.indices + i * 2, 2);
            v = swap ? __builtin_bswap16(v) : v;
            lo = std::min(lo, v);
            hi = std::max(hi, uint16_t(v == 0xFFFF ? 0 : v));
        }
        min = lo;
        max = hi;
    }
    low = int64_t(min) + a.base_vertex;
    high = int64_t(max) + a.base_vertex + 1;
    return min <= max;
}

void CopyDraw(const DrawArgs& a, size_t stream_count, bool whole, Command& c) {
    c.draw = a;
    c.streams.assign(a.streams, a.streams + (a.streams ? stream_count : 0));
    c.draw.streams = c.streams.empty() ? nullptr : c.streams.data();
    if (a.fenced) return;
    int64_t low = 0;
    int64_t high = UINT32_MAX;
    // computed indices may read any vertex
    bool any = whole || VertexRange(a, low, high);
    size_t index_bytes = a.indices ? size_t(a.count) * (a.index32 ? 4 : 2) : 0;

    // linear search
    struct Span {
        const uint8_t* data;
        uint32_t stride;
        uint32_t first, end;
        size_t at;
    };
    static thread_local std::vector<Span> spans;
    spans.clear();
    auto find = [&](const StreamFetch& sf) {
        uint32_t stride = std::max(sf.fetch.stride, 4u);
        auto same = [&](const Span& p) { return p.data == sf.data && p.stride == stride; };
        return std::find_if(spans.begin(), spans.end(), same);
    };
    size_t total = index_bytes;
    for (const StreamFetch& sf : c.streams) {
        uint32_t stride = std::max(sf.fetch.stride, 4u);
        if (find(sf) != spans.end()) continue;
        Span& span = spans.emplace_back();
        uint64_t first = std::max<uint64_t>(uint64_t(std::max<int64_t>(low, 0)) * stride, sf.first);
        uint64_t end = std::min<uint64_t>(uint64_t(std::max<int64_t>(high, 0)) * stride, sf.size);
        if (!sf.data || !any || end <= first) first = end = sf.first;
        span = {sf.data, stride, uint32_t(first), uint32_t(end), total};
        total += end - first;
    }

    c.data.resize(total);
    if (index_bytes) {
        if (!a.joined) std::memcpy(c.data.data(), a.indices, index_bytes);
        c.draw.indices = c.data.data();
    }
    for (StreamFetch& sf : c.streams) {
        const Span& span = *find(sf);
        uint8_t* to = c.data.data() + span.at;
        if (span.end > span.first) std::memcpy(to, sf.data + (span.first - sf.first), span.end - span.first);
        sf.data = to;
        sf.first = span.first;
        sf.size = span.end;
    }
}

// a draw unlike c only in its indices goes into c
bool JoinDraw(const State& s, const DrawArgs& a, size_t stream_count, Command& c) {
    DrawArgs& to = c.draw;
    auto whole = [](const DrawArgs& d) {
        return d.fenced && d.prim == kPrimTriangleList && d.indices && d.count && d.count % 3 == 0;
    };
    if (!whole(to) || !whole(a) || to.count + a.count > kJoinedIndices) return false;
    if (a.index32 != to.index32 || a.index_endian != to.index_endian || a.base_vertex != to.base_vertex ||
        a.both_faces != to.both_faces || IsVolume(s, a) || IsVolume(s, to)) {
        return false;
    }
    if (!a.streams || c.streams.size() != stream_count ||
        std::memcmp(a.streams, c.streams.data(), stream_count * sizeof(StreamFetch)) != 0) {
        return false;
    }
    size_t index = a.index32 ? 4 : 2;
    size_t at = to.count * index;
    if (!to.joined) c.data.assign(to.indices, to.indices + at);
    c.data.insert(c.data.end(), a.indices, a.indices + a.count * index);
    to.joined = true;
    to.indices = c.data.data();
    to.count += a.count;
    return true;
}

void CopyBlocks(const uint8_t* from, uint8_t* to, const uint64_t (&mask)[4]) {
    for (uint32_t w = 0; w < 4; w++) {
        for (uint64_t m = mask[w]; m;) {
            uint32_t first = uint32_t(std::countr_zero(m));
            uint32_t run = uint32_t(std::countr_one(m >> first));
            uint32_t at = (w * 64 + first) * kBlock;
            std::memcpy(to + at, from + at, run * kBlock);
            m = first + run < 64 ? m & (~0ull << (first + run)) : 0;
        }
    }
}

// copied, as the title may rewrite them at once
void Detach(Command& c, bool whole) {
    static thread_local std::vector<StreamFetch> streams;
    streams = c.streams;
    DrawArgs a = c.draw;
    a.streams = streams.empty() ? nullptr : streams.data();
    a.fenced = false;
    CopyDraw(a, streams.size(), whole, c);
}

// read only until drawn; false: written too often
bool HoldDraw(const Command& c, bool whole) {
    const DrawArgs& a = c.draw;
    auto hold = [&](const uint8_t* bytes, uint64_t size) {
        if (!bytes || !size) return true;
        uint64_t at = uint64_t(bytes - mem::Base());
        if (at != uint32_t(at) || !mem::InPhysical(uint32_t(at))) return false;
        return mem::Hold(mem::PhysicalFromVirtual(uint32_t(at)), uint32_t(size), c.seq);
    };
    int64_t low = 0;
    int64_t high = UINT32_MAX;
    bool any = whole || VertexRange(a, low, high);
    bool held = !a.indices || a.joined || hold(a.indices, uint64_t(a.count) * (a.index32 ? 4 : 2));
    for (const StreamFetch& sf : c.streams) {
        uint32_t stride = std::max(sf.fetch.stride, 4u);
        uint64_t first = std::max<uint64_t>(uint64_t(std::max<int64_t>(low, 0)) * stride, sf.first);
        uint64_t end = std::min<uint64_t>(uint64_t(std::max<int64_t>(high, 0)) * stride, sf.size);
        if (any && end > first) held = hold(sf.data + (first - sf.first), end - first) && held;
    }
    return held;
}

// a write into a held page waits for its draws
std::atomic<uint64_t>* g_ran = nullptr;
std::thread::id g_render_thread;
std::atomic<bool> g_render_running{false};  // a stopped render thread runs nothing more, so nothing waits on it

void WaitForRan(uint64_t until) {
    if (!g_ran || std::this_thread::get_id() == g_render_thread) return;
    auto start = std::chrono::steady_clock::now();
    bool reported = false;
    for (uint32_t spins = 0; g_render_running && g_ran->load(std::memory_order_acquire) < until; spins++) {
        if (spins < kSpins) {
            _mm_pause();
            continue;
        }
        std::this_thread::yield();
        if (!reported && std::chrono::steady_clock::now() - start > std::chrono::seconds(1)) {
            reported = true;
            LOGE("GPU: a write into a held page waits on draw %llu, the render thread is at %llu",
                 (unsigned long long)until, (unsigned long long)g_ran->load());
        }
    }
}

// never lowered
void PassFence(uint32_t* where, uint32_t value) {
    std::atomic_ref<uint32_t> at(*where);
    uint32_t now = at.load(std::memory_order_relaxed);
    auto later = [&] { return int32_t(__builtin_bswap32(value) - __builtin_bswap32(now)) > 0; };
    while (later() && !at.compare_exchange_weak(now, value, std::memory_order_release)) {
    }
}

class ThreadedBackend final : public Backend {
public:
    explicit ThreadedBackend(app::Renderer renderer) : renderer_(renderer) {
        std::fill(std::begin(answered_), std::end(answered_), kNotEnded);
        std::fill(std::begin(polled_), std::end(polled_), kNotEnded);
    }
    ~ThreadedBackend() override {
        {
            std::lock_guard lock(queue_lock_);
            stop_ = true;
        }
        g_render_running = false;
        ready_.notify_all();
        if (thread_.joinable()) thread_.join();
        g_ran = nullptr;
    }

    bool Init(uint32_t width, uint32_t height) override {
        width_ = width;
        height_ = height;
        LogSupport();
        if (!Start(renderer_) && !StartOther(renderer_)) return false;
        thread_ = std::thread([this] {
            kernel::UseHostCores();
            kernel::RaiseFrameThread();
            Run();
        });
        g_render_thread = thread_.get_id();
        g_ran = &ran_;
        g_render_running = true;
        mem::SetHoldWait(WaitForRan);
        return true;
    }
    void Adopt(Shader& s, const std::string& hlsl) override { inner_->Adopt(s, hlsl); }

    void Draw(const State& s, const DrawArgs& a) override {
        if (g_calls) NoteDraw(s, a);
        if (!s.vs) return;
        std::unique_ptr<Command> c = New(Op::Draw);
        const ShaderInfo& vs = inner_->Info(s.vs);
        uint64_t consts[4] = {vs.constants[0], vs.constants[1]};
        uint64_t fetches[1] = {};
        AddFetchBlocks(vs, fetches[0]);
        if (s.ps) {
            const ShaderInfo& ps = inner_->Info(s.ps);
            consts[2] = ps.constants[0];
            consts[3] = ps.constants[1];
            AddFetchBlocks(ps, fetches[0]);
        }
        recorded_banks_.Record(s, *c, consts, fetches);
        ExportStream e = FindExportStream(s);
        bool same = c->rest_same && c->changes.empty() && !e.count && !g_calls && !g_render_hooks;
        if (same && !pending_.empty() && pending_.back()->op == Op::Draw && pending_.back()->banks == c->banks &&
            JoinDraw(s, a, vs.fetches.size(), *pending_.back())) {
            spare_.push_back(std::move(c));
            return;
        }
        CopyDraw(a, vs.fetches.size(), vs.fetch_anywhere, *c);
        if (e.count) exports_.insert(e.base);
        Push(std::move(c));
    }
    void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
               const Rect* rect) override {
        if (g_calls) g_calls.Add("clear flags %X colour %g %g %g %g z %g", flags, color[0], color[1], color[2], color[3], z);
        std::unique_ptr<Command> c = New(Op::Clear);
        recorded_banks_.Record(s, *c, kNoConstants, kNoFetches);
        c->flags = flags;
        std::memcpy(c->color, color, sizeof(c->color));
        c->z = z;
        c->stencil = stencil;
        c->has_rect = rect != nullptr;
        if (rect) c->rect = *rect;
        Push(std::move(c));
    }
    void Resolve(const State& s, const ResolveArgs& r) override {
        if (g_calls) g_calls.Add("resolve %u to %08X format %u clear %X", r.source, r.dst_base, r.dst_format, r.clear);
        std::unique_ptr<Command> c = New(Op::Resolve);
        recorded_banks_.Record(s, *c, kNoConstants, kNoFetches);
        c->resolve = r;
        Push(std::move(c));
    }
    void HookCommand(const State& s, uint32_t id, const float* p, uint32_t n) override {
        if (g_calls) g_calls.Add("hook command %u", id);
        std::unique_ptr<Command> c = New(Op::Hook);
        recorded_banks_.Record(s, *c, kNoConstants, kNoFetches);
        c->id = id;
        const uint8_t* values = reinterpret_cast<const uint8_t*>(p);
        c->data.assign(values, values + n * sizeof(float));
        Push(std::move(c));
    }
    void Copy(const CopyArgs& a) override {
        if (g_calls) {
            uint32_t from = xenos::DecodeTextureFetch(a.src).base;
            uint32_t to = xenos::DecodeTextureFetch(a.dst).base;
            g_calls.Add("cpu copies or locks: reads %08X writes %08X", from, to);
        }
        std::unique_ptr<Command> c = New(Op::Copy);
        c->copy = a;
        Push(std::move(c));
    }
    void ReadExports(uint32_t base) override {
        if (!exports_.count(base)) return;
        if (g_calls) g_calls.Add("cpu waits for the memory exports at %08X", base);
        exports_.clear();
        Run([base](Backend& b, uint64_t) { b.ReadExports(base); });
        WaitForRan(recorded_);
    }
    void Present(const uint32_t front[6]) override {
        bool capture = !g_calls && g_capture.exchange(false);
        if (g_calls) FinishCalls(front);
        std::unique_ptr<Command> c = New(Op::Present);
        std::memcpy(c->front, front, sizeof(c->front));
        c->capture = capture;
        // the renderer numbers its frames from its start
        if (capture) g_calls.Open(call_dir_ = CaptureFolder(queued_presents_ - renderer_first_));
        Push(std::move(c));
        {
            std::unique_lock lock(queue_lock_);
            queued_presents_++;
            app::CostTimer timer(app::g_cost.game_wait_ns);
            presented_.wait(lock, [&] { return presents_ + 1 >= queued_presents_; });
        }
        if (inner_->Lost()) {
            Recover();
        } else if (app::Get().renderer != renderer_) {
            Swap();
        }
    }
    void SetGamma(const uint16_t* ramp) override {
        constexpr size_t kEntries = 3 * 256;
        ramp_.assign(ramp, ramp + kEntries);
        Run([ramp = ramp_](Backend& b, uint64_t) { b.SetGamma(ramp.data()); });
    }
    void BeginQuery(uint32_t query) override {
        if (g_calls) g_calls.Add("begin query %u", query);
        {
            std::lock_guard lock(queue_lock_);
            uint32_t slot = query % kQuerySlots;
            ended_[slot] = kNotEnded;
            open_[slot] = true;
            queries_[slot] = query;
            carried_[slot] = 0;
        }
        std::unique_ptr<Command> c = New(Op::BeginQuery);
        c->query = query;
        Push(std::move(c));
    }
    void EndQuery(uint32_t query) override {
        if (g_calls) g_calls.Add("end query %u", query);
        std::unique_ptr<Command> c = New(Op::EndQuery);
        c->query = query;
        uint64_t seq = Push(std::move(c));
        std::lock_guard lock(queue_lock_);
        ended_[query % kQuerySlots] = seq;
        open_[query % kQuerySlots] = false;
        ended_at_[query % kQuerySlots] = queued_presents_;
    }
    bool QueryResult(uint32_t query, uint32_t& samples) override {
        uint32_t slot = query % kQuerySlots;
        uint64_t ended;
        bool queued, late;
        {
            std::lock_guard lock(queue_lock_);
            ended = ended_[slot];
            if (ended != kNotEnded && answered_[slot] == ended && ended <= ran_) {
                    samples = answers_[slot];
                    return true;
                }
            late = ended != kNotEnded && queued_presents_ - ended_at_[slot] >= kLateAge;
            queued = !late && (ended > ran_ || polled_[slot] == ended);
            if (!queued) polled_[slot] = ended;
        }
        if (queued) {
            Flush();
            return false;
        }
        std::unique_ptr<Command> c = New(Op::Poll);
        c->query = query;
        c->ended = ended;
        c->wait = late;
        uint64_t seq = Push(std::move(c));
        if (!late) return false;
        Flush();
        for (uint32_t spins = 0; ran_.load(std::memory_order_acquire) < seq; spins++) {
            if (spins < kSpins) {
                _mm_pause();
            } else {
                std::this_thread::yield();
            }
        }
        std::lock_guard lock(queue_lock_);
        if (ended_[slot] != ended || answered_[slot] != ended) return false;
        samples = answers_[slot];
        return true;
    }
    void Signal(uint32_t* where, uint32_t value) override {
        std::unique_ptr<Command> c = New(Op::Signal);
        c->where = where;
        c->value = value;
        {
            std::lock_guard lock(queue_lock_);
            signal_where_ = where;
            signal_value_ = value;
        }
        Push(std::move(c));
    }
    void Run(std::function<void(Backend&, uint64_t)> job) override {
        // a command buffer the title recorded, whose draws only draws.txt lists
        if (g_calls) g_calls.Add("run a job");
        std::unique_ptr<Command> c = New(Op::Job);
        c->job = std::move(job);
        Push(std::move(c));
    }
    void PassSignals() override {
        while (PassNextSignal()) {
        }
    }
    // earlier draws copy their data, so the title never waits
    bool PassNextSignal() override {
        uint32_t* where;
        uint32_t value;
        uint64_t reading;
        bool more = false;
        Flush();
        {
            std::lock_guard lock(queue_lock_);
            if (!signal_where_) return false;
            auto is_signal = [](const std::unique_ptr<Command>& c) { return c->op == Op::Signal; };
            auto signal = std::find_if(queue_.begin(), queue_.end(), is_signal);
            uint64_t job = 0;
            for (auto it = queue_.begin(); it != signal; ++it) {
                Command& c = **it;
                if (c.op == Op::Draw && c.draw.fenced && !c.held) {
                    bool whole = c.state.vs->info.fetch_anywhere;
                    c.held = HoldDraw(c, whole);
                    if (!c.held) Detach(c, whole);
                }
                if (c.op == Op::Job) job = c.seq;
            }
            // none queued: the last one is running or ran
            where = signal_where_;
            value = signal_value_;
            if (signal != queue_.end()) {
                where = (*signal)->where;
                value = (*signal)->value;
                more = std::any_of(std::next(signal), queue_.end(), is_signal);
                free_.push_back(std::move(*signal));
                queue_.erase(signal);
            }
            reading = std::max(reading_, job);
        }
        for (uint32_t spins = 0; ran_.load(std::memory_order_acquire) < reading; spins++) {
            if (spins < kSpins) {
                _mm_pause();
            } else {
                std::this_thread::yield();
            }
        }
        fences_.fetch_add(1, std::memory_order_release);
        PassFence(where, value);
        return more;
    }

private:
    void NoteDraw(const State& s, const DrawArgs& a) {
        if (!s.vs) return g_calls.Add("draw prim %u count %u without a vertex shader, left out", a.prim, a.count);
        ExportStream e = FindExportStream(s);
        char exports[64] = "";
        if (e.count) std::snprintf(exports, sizeof(exports), " exports %u to %08X", e.count, e.base);
        g_calls.Add("draw prim %u count %u vs %016llx ps %016llx%s", a.prim, a.count,
                   static_cast<unsigned long long>(s.vs->hash), s.ps ? static_cast<unsigned long long>(s.ps->hash) : 0,
                   exports);
    }

    // the title stands still, its memory matches the calls
    void FinishCalls(const uint32_t front[6]) {
        g_calls.Add("present %08X", xenos::DecodeTextureFetch(front).base);
        g_calls.Close();
        kernel::WriteState(call_dir_);
    }

    bool Start(app::Renderer r) {
        // D3D12 opens the title's memory only with no page read only
        mem::Unwatch(mem::kPhysical64k, mem::kPhysicalSize);
        inner_ = CreateRenderer(r);
        if (!inner_ || !inner_->Init(width_, height_)) {
            LOGE("Renderer: %s could not be started", app::RendererName(r));
            inner_.reset();
            return false;
        }
        renderer_ = r;
        renderer_first_ = queued_presents_;
        LOGR("Renderer: %s", app::RendererName(r));
        ForEachShader([&](Shader& s, const std::string& hlsl) { inner_->Adopt(s, hlsl); });
        if (!ramp_.empty()) inner_->SetGamma(ramp_.data());
        std::lock_guard lock(queue_lock_);
        for (uint32_t slot = 0; slot < kQuerySlots; slot++)
            if (open_[slot]) inner_->BeginQuery(queries_[slot]);
        return true;
    }

    // skip excluded; the settings keep it
    bool StartOther(app::Renderer skip) {
        for (app::Renderer r : {app::Renderer::D3D12, app::Renderer::D3D11, app::Renderer::Vulkan}) {
            if (r == skip || !Start(r)) continue;
            LOGR("Renderer: %s in place of %s", app::RendererName(r), app::RendererName(skip));
            app::Get().renderer = r;
            app::Save();
            return true;
        }
        return false;
    }

    void Stop() {
        std::promise<void> ran;
        Run([&ran](Backend&, uint64_t) { ran.set_value(); });
        ran.get_future().wait();
        AnswerQueries();
        inner_.reset();
    }

    // leaving renderer answers every query
    void AnswerQueries() {
        auto until = std::chrono::steady_clock::now() + kAnswerWait;
        std::lock_guard lock(queue_lock_);
        for (uint32_t slot = 0; slot < kQuerySlots; slot++) {
            bool ended = ended_[slot] && ended_[slot] != kNotEnded && answered_[slot] != ended_[slot];
            if (!open_[slot] && !ended) continue;
            if (open_[slot]) inner_->EndQuery(queries_[slot]);
            uint32_t samples = 0;
            bool done = inner_->QueryResult(queries_[slot], samples);
            while (!done && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
                done = inner_->QueryResult(queries_[slot], samples);
            }
            if (!done) samples = kAllSeen;
            if (open_[slot]) {
                carried_[slot] = samples;
                continue;
            }
            answered_[slot] = ended_[slot];
            answers_[slot] = samples + carried_[slot];
            polled_[slot] = kNotEnded;
        }
    }

    void Swap() {
        app::Renderer want = app::Get().renderer;
        app::Renderer was = renderer_;
        LOGR("Renderer: %s to %s", app::RendererName(was), app::RendererName(want));
        Stop();
        if (Start(want)) return;
        app::Get().renderer = was;
        if (Start(was)) {
            app::Save();
        } else if (!StartOther(was)) {
            NoRenderer();
        }
    }

    void Recover() {
        app::Renderer lost = renderer_;
        LOGE("Renderer: %s lost the GPU", app::RendererName(lost));
        Stop();
        if (!StartOther(lost) && !Start(lost)) NoRenderer();
    }

    std::unique_ptr<Command> New(Op op) {
        if (spare_.empty()) {
            std::lock_guard lock(queue_lock_);
            std::swap(spare_, free_);
        }
        std::unique_ptr<Command> c;
        if (!spare_.empty()) {
            c = std::move(spare_.back());
            spare_.pop_back();
        }
        if (!spare_.empty()) {
            const char* next = reinterpret_cast<const char*>(spare_.back().get());
            for (size_t at = 0; at < sizeof(Command); at += 64) __builtin_prefetch(next + at, 1);
        }
        if (!c) c = std::make_unique<Command>();
        c->op = op;
        c->wait = false;
        c->banks = 0;
        c->changes.clear();
        c->held = false;
        return c;
    }

    // a lock and wake per draw cost more than batching
    uint64_t Push(std::unique_ptr<Command> c) {
        constexpr Op kBatched[] = {Op::Draw, Op::Clear, Op::BeginQuery, Op::EndQuery, Op::Poll, Op::Hook};
        bool now = std::find(std::begin(kBatched), std::end(kBatched), c->op) == std::end(kBatched);
        uint64_t seq = c->seq = ++recorded_;
        pending_.push_back(std::move(c));
        if (now || pending_.size() >= kWakeBatch) Flush();
        return seq;
    }

    void Flush() {
        if (pending_.empty()) return;
        {
            std::lock_guard lock(queue_lock_);
            for (std::unique_ptr<Command>& c : pending_) queue_.push_back(std::move(c));
        }
        pending_.clear();
        ready_.notify_one();
    }

    // c's banks into state_, the register blocks written noted for Keep
    void ApplyBanks(const Command& c) {
        ran_banks_.Apply(c, state_);
        written_regs_[0] |= state_.kept_regs[0];
        written_regs_[1] |= state_.kept_regs[1];
    }

    void Execute(Command& c) {
        if (c.banks) ApplyBanks(c);
        switch (c.op) {
            case Op::Draw:
                c.draw.fences = fences_.load(std::memory_order_acquire);
                inner_->Draw(state_, c.draw);
                break;
            case Op::Clear:
                inner_->Clear(state_, c.flags, c.color, c.z, c.stencil, c.has_rect ? &c.rect : nullptr);
                break;
            case Op::Resolve: inner_->Resolve(state_, c.resolve); break;
            case Op::Copy: inner_->Copy(c.copy); break;
            case Op::Present:
                if (c.capture) g_capture = true;
                inner_->Present(c.front);
                if (c.capture) g_capture = false;  // a renderer without a capture leaves it
                AnswerEnded(c.seq);
                break;
            case Op::BeginQuery: inner_->BeginQuery(c.query); break;
            case Op::EndQuery: inner_->EndQuery(c.query); break;
            case Op::Poll: Answer(c); break;
            case Op::Signal:
                fences_.fetch_add(1, std::memory_order_release);
                PassFence(c.where, c.value);
                break;
            case Op::Hook:
                inner_->HookCommand(state_, c.id, reinterpret_cast<const float*>(c.data.data()),
                                    uint32_t(c.data.size() / sizeof(float)));
                break;
            case Op::Job:
                c.job(*inner_, fences_.load(std::memory_order_acquire));
                c.job = nullptr;
                break;
        }
    }

    struct Kept;

    void Keep(Command& c) {
        Kept& k = kept_[kept_count_++];
        static_cast<StateRest&>(k.state) = state_;
        // a block never written is 0 in both
        const uint8_t* regs = reinterpret_cast<const uint8_t*>(state_.regs);
        uint8_t* kept = reinterpret_cast<uint8_t*>(k.state.regs);
        for (uint32_t w = 0; w < 2; w++) {
            for (uint64_t m = written_regs_[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                std::memcpy(kept + at, regs + at, kBlock);
            }
        }
        const ShaderInfo& vs = inner_->Info(state_.vs);
        uint64_t read[4] = {vs.constants[0], vs.constants[1]};
        if (state_.ps) {
            const ShaderInfo& ps = inner_->Info(state_.ps);
            read[2] = ps.constants[0];
            read[3] = ps.constants[1];
        }
        // unchanged banks shared, not copied (2 KB each)
        const Kept* before = kept_count_ > 1 ? &kept_[kept_count_ - 2] : nullptr;
        KeepBanks(k, before, read);
        k.draw = &c.draw;
        kept_last_ = c.seq;
    }

    void KeepBanks(Kept& k, const Kept* before, const uint64_t (&read)[4]) {
        uint8_t* banks = k.banks;
        if (state_.consts) {
            bool held = before && before->state.consts && !ran_banks_.DirtyConsts(read);
            for (uint32_t w = 0; w < 4 && held; w++) held = !(read[w] & ~before->read[w]);
            if (held) {
                k.state.consts = before->state.consts;
                std::copy(std::begin(before->read), std::end(before->read), k.read);
            } else {
                CopyBlocks(state_.consts, banks, read);
                k.state.consts = banks;
                std::copy(std::begin(read), std::end(read), k.read);
                ran_banks_.CleanConsts();
            }
        }
        auto keep = [&](const uint8_t* from, const uint8_t*& to, const uint8_t* before_at, uint32_t bank) {
            if (!from) return;
            uint32_t first = kBankAt[bank] / kBlock, count = kBankBytes[bank] / kBlock;
            if (before_at && !ran_banks_.Dirty(first, count)) {
                to = before_at;
                return;
            }
            uint8_t* at = banks + kBankAt[bank] - kRegBytes;
            std::memcpy(at, from, kBankBytes[bank]);
            to = at;
            ran_banks_.Clean(first, count);
        };
        keep(state_.bools, k.state.bools, before ? before->state.bools : nullptr, kBools);
        keep(state_.loops, k.state.loops, before ? before->state.loops : nullptr, kLoops);
        keep(state_.fetch, k.state.fetch, before ? before->state.fetch : nullptr, kFetch);
    }

    void DrawKept() {
        if (!kept_count_) return;
        inner_->DrawBatch(kept_count_, [&](size_t i, const State*& s, const DrawArgs*& a) {
            s = &kept_[i].state;
            a = kept_[i].draw;
        });
        kept_count_ = 0;
        ran_.store(kept_last_, std::memory_order_release);
    }

    // answered at present once the GPU counted them
    void AnswerEnded(uint64_t upto) {
        struct Ended { uint32_t slot, query; uint64_t seq; };
        std::vector<Ended> ended;
        {
            std::lock_guard lock(queue_lock_);
            for (uint32_t slot = 0; slot < kQuerySlots; slot++) {
                uint64_t e = ended_[slot];
                if (e && e != kNotEnded && e < upto && answered_[slot] != e) ended.push_back({slot, queries_[slot], e});
            }
        }
        for (const Ended& q : ended) {
            uint32_t slot = q.slot;
            uint64_t e = q.seq;
            uint32_t samples = 0;
            if (!inner_->QueryResult(q.query, samples)) continue;
            std::lock_guard lock(queue_lock_);
            if (ended_[slot] != e) continue;
            answered_[slot] = e;
            answers_[slot] = samples + carried_[slot];
        }
    }

    void Answer(const Command& c) {
        uint32_t samples = 0;
        // a lost GPU never answers, the title would wait forever
        bool done = inner_->QueryResult(c.query, samples) || inner_->Lost();
        auto until = std::chrono::steady_clock::now() + kLateWait;
        if (!done && c.wait) {
            app::CostTimer timer(app::g_cost.gpu_wait_ns);
            while (!done && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
                done = inner_->QueryResult(c.query, samples);
            }
        }
        uint32_t slot = c.query % kQuerySlots;
        std::lock_guard lock(queue_lock_);
        if (ended_[slot] != c.ended) return;
        polled_[slot] = kNotEnded;
        if (!done) return;
        answered_[slot] = c.ended;
        answers_[slot] = samples + carried_[slot];
    }

    // one lock per batch
    void Run() {
        std::vector<std::unique_ptr<Command>> batch;
        bool gather = false;
        for (;;) {
            {
                std::unique_lock lock(queue_lock_);
                Retire(batch);
                if (queue_.empty()) {
                    app::CostTimer timer(app::g_cost.idle_ns);
                ready_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                }
                if (queue_.empty()) return;
                gather = inner_->BatchesDraws();
                Take(batch, gather);
            }
            for (std::unique_ptr<Command>& c : batch) {
                if (c->op == Op::Draw) app::g_cost.draws.fetch_add(1, std::memory_order_relaxed);
                if (c->op == Op::Draw && gather && kept_count_ < kBatchDraws) {
                    if (c->banks) ApplyBanks(*c);
                    c->draw.fences = fences_.load(std::memory_order_acquire);
                    Keep(*c);
                    continue;
                }
                DrawKept();
                Execute(*c);
                ran_.store(c->seq, std::memory_order_release);
                // Stop frees the renderer as soon as its job has run
                if (c->op != Op::Job) gather = inner_->BatchesDraws();
            }
            DrawKept();
        }
    }

    void Take(std::vector<std::unique_ptr<Command>>& batch, bool gather) {
        reading_ = 0;
        auto more = [&] {
            if (queue_.empty()) return false;
            if (batch.size() < kRunBatch) return true;
            return gather && batch.size() < kBatchDraws && queue_.front()->op == Op::Draw;
        };
        while (more()) {
            std::unique_ptr<Command>& c = batch.emplace_back(std::move(queue_.front()));
            queue_.pop_front();
            if ((c->op == Op::Draw && c->draw.fenced) || c->op == Op::Job) reading_ = c->seq;
            if (c->op == Op::Present) break;
        }
    }

    void Retire(std::vector<std::unique_ptr<Command>>& batch) {
        for (std::unique_ptr<Command>& c : batch) {
            if (c->op == Op::Present) {
                presents_++;
                presented_.notify_all();
            }
            free_.push_back(std::move(c));
        }
        batch.clear();
    }

    std::unique_ptr<Backend> inner_;
    app::Renderer renderer_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    std::vector<uint16_t> ramp_;
    Banks recorded_banks_;
    Banks ran_banks_;
    State state_;
    uint64_t written_regs_[4] = {};  // blocks of state_.regs any command wrote, a bit each
    struct Kept {
        State state;
        alignas(64) uint8_t banks[kBankTotal - kRegBytes];
        const DrawArgs* draw = nullptr;
        uint64_t read[4] = {};
    };
    std::vector<Kept> kept_ = std::vector<Kept>(kBatchDraws);
    size_t kept_count_ = 0;
    uint64_t kept_last_ = 0;
    std::thread thread_;
    std::mutex queue_lock_;
    std::condition_variable ready_;
    std::condition_variable presented_;
    std::deque<std::unique_ptr<Command>> queue_;
    std::vector<std::unique_ptr<Command>> free_;
    // one recording thread at a time
    std::vector<std::unique_ptr<Command>> spare_;
    std::vector<std::unique_ptr<Command>> pending_;
    uint64_t recorded_ = 0;
    std::unordered_set<uint32_t> exports_;  // where draws exported memory the title has not read yet
    uint64_t ended_[kQuerySlots] = {};
    uint64_t answered_[kQuerySlots];
    uint32_t answers_[kQuerySlots] = {};
    uint64_t polled_[kQuerySlots];
    bool open_[kQuerySlots] = {};
    uint32_t queries_[kQuerySlots] = {};
    uint32_t carried_[kQuerySlots] = {};
    std::atomic<uint64_t> ran_{0};
    std::atomic<uint64_t> fences_{0};
    uint64_t queued_presents_ = 0;
    uint64_t ended_at_[kQuerySlots] = {};
    uint64_t renderer_first_ = 0;  // queued_presents_ as inner_ started
    std::filesystem::path call_dir_;  // where g_calls writes
    uint64_t presents_ = 0;
    uint32_t* signal_where_ = nullptr;
    uint32_t signal_value_ = 0;
    uint64_t reading_ = 0;
    bool stop_ = false;
};

}  // namespace

std::unique_ptr<Backend> Threaded(app::Renderer renderer) {
    return std::make_unique<ThreadedBackend>(renderer);
}

}  // namespace gpu
