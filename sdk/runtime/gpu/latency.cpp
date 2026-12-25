// Anti latency: waits on each frame's fence, delays the next simulation
#include "gpu/latency.h"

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
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

#include "core/log.h"

namespace gpu::latency {

namespace {

using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;

constexpr uint64_t kTracked = 8;
constexpr double kSmoothing = 0.1;
constexpr double kEarly = 0.1;       // lands early by this share so the GPU never idles
constexpr Ms kMaxWait{50.0};
constexpr Ms kStaleStart{100.0};

struct Frame {
    std::shared_ptr<FrameFence> fence;
    uint64_t value = 0;
    Clock::time_point first;
    Clock::time_point done;
};

struct Tracker {
    std::atomic<bool> on{false};
    std::mutex lock;
    std::condition_variable submitted;
    std::condition_variable finished;
    Frame frames[kTracked];
    uint64_t sent = 0;
    uint64_t done = 0;
    bool executed = false;
    Clock::time_point first;
    std::deque<Clock::time_point> starts;
    double gpu_ms = 0.0;
    double cpu_ms = 0.0;
};

Tracker g;

Clock::duration Span(double ms) { return std::chrono::duration_cast<Clock::duration>(Ms(ms)); }

double Smooth(double average, double sample) {
    if (average == 0.0) return sample;
    return average + (sample - average) * kSmoothing;
}

void WaitForFrames() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    std::unique_lock lock(g.lock);
    for (;;) {
        g.submitted.wait(lock, [] { return g.done < g.sent; });
        Frame& f = g.frames[g.done % kTracked];
        std::shared_ptr<FrameFence> fence = std::move(f.fence);
        uint64_t value = f.value;
        lock.unlock();
        fence->Wait(value);
        fence.reset();
        Clock::time_point now = Clock::now();
        lock.lock();
        Clock::time_point began = f.first;
        if (g.done) began = std::max(began, g.frames[(g.done - 1) % kTracked].done);
        f.done = now;
        g.gpu_ms = Smooth(g.gpu_ms, Ms(now - began).count());
        g.done++;
        g.finished.notify_all();
    }
}

Clock::time_point GpuFreeAt(Clock::time_point now) {
    Clock::duration gpu = Span(g.gpu_ms);
    Clock::duration cpu = Span(g.cpu_ms);
    Clock::time_point free = now;
    if (uint64_t on_gpu = g.sent - g.done) {
        free = g.frames[g.done % kTracked].first;
        if (g.done) free = std::max(free, g.frames[(g.done - 1) % kTracked].done);
        free += gpu * int64_t(on_gpu);
    }
    for (Clock::time_point s : g.starts) free = std::max(free, s + cpu) + gpu;
    return free;
}

void SleepUntil(Clock::time_point wake) {
    while (Clock::now() + std::chrono::milliseconds(2) < wake) Sleep(1);
    while (Clock::now() < wake) std::this_thread::yield();
}

}  // namespace

void Enable(bool on) {
    if (g.on.exchange(on) == on) return;
    LOGR("anti latency %s", on ? "on" : "off");
    std::lock_guard lock(g.lock);
    g.starts.clear();
    g.executed = false;
    g.gpu_ms = 0.0;
    g.cpu_ms = 0.0;
}

void Executed() {
    if (!g.on) return;
    std::lock_guard lock(g.lock);
    if (g.executed) return;
    g.executed = true;
    g.first = Clock::now();
}

void Submitted(const std::shared_ptr<FrameFence>& fence, uint64_t value) {
    if (!g.on) return;
    static std::once_flag started;
    std::call_once(started, [] { std::thread(WaitForFrames).detach(); });
    Clock::time_point now = Clock::now();
    std::lock_guard lock(g.lock);
    if (g.sent - g.done >= kTracked) return;
    Frame& f = g.frames[g.sent % kTracked];
    f.fence = fence;
    f.value = value;
    f.first = g.executed ? g.first : now;
    g.executed = false;
    g.sent++;
    if (!g.starts.empty()) {
        g.cpu_ms = Smooth(g.cpu_ms, Ms(now - g.starts.front()).count());
        g.starts.pop_front();
    }
    g.submitted.notify_one();
}

void SimulationStart() {
    if (!g.on) return;
    Clock::time_point entered = Clock::now();
    std::unique_lock lock(g.lock);
    // never more than one frame ahead on the GPU
    g.finished.wait_for(lock, kMaxWait, [] { return g.sent - g.done <= 1; });
    Clock::time_point now = Clock::now();
    while (!g.starts.empty() && now - g.starts.front() > kStaleStart) g.starts.pop_front();
    Clock::time_point wake = GpuFreeAt(now) - Span(g.cpu_ms + g.gpu_ms * kEarly);
    wake = std::min(wake, entered + std::chrono::duration_cast<Clock::duration>(kMaxWait));
    lock.unlock();
    SleepUntil(wake);
    now = Clock::now();
    lock.lock();
    g.starts.push_back(now);
}

}  // namespace gpu::latency
