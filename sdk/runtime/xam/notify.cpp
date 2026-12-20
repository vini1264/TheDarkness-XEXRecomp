#include <deque>
#include <mutex>

#include "xam/xam.h"

namespace xam {

using namespace kernel;

namespace {

constexpr uint32_t kAreaSystem = 0x1;
constexpr uint32_t kSignedInUsers = 0x1;

struct Note {
    uint32_t id;
    uint32_t param;
    bool held;
};

struct Listener : Object {
    uint64_t mask = 0;
    std::deque<Note> queue;
    Listener() : Object(ObjType::Event) { notification = true; }
};

std::mutex g_lock;
std::vector<std::weak_ptr<Listener>> g_listeners;

uint64_t AreaOf(uint32_t id) { return 1ull << (id >> 25); }

void Push(Listener& l, uint32_t id, uint32_t param, bool held = false) {
    if (!(l.mask & AreaOf(id))) return;
    l.queue.push_back({id, param, held});
    SetEvent(l);
}

void PushAll(uint32_t id, uint32_t param, bool held) {
    std::lock_guard<std::mutex> lock(g_lock);
    for (auto& w : g_listeners)
        if (auto l = w.lock()) Push(*l, id, param, held);
}

}  // namespace

void Notify(uint32_t id, uint32_t param) { PushAll(id, param, false); }

// close shows a poll later
void ShowUi() {
    PushAll(kNotifyUi, 1, false);
    PushAll(kNotifyUi, 0, true);
}

}  // namespace xam

namespace kernel {

using namespace xam;

XAM_EXPORT(0x28A, XamNotifyCreateListener) {
    auto l = std::make_shared<Listener>();
    l->mask = a[0];
    std::lock_guard<std::mutex> lock(g_lock);
    g_listeners.push_back(l);
    if (l->mask & kAreaSystem) Push(*l, kNotifySigninChanged, kSignedInUsers);
    return NewHandle(l);
}

XAM_EXPORT(0x28B, XNotifyGetNext) {
    auto l = std::dynamic_pointer_cast<Listener>(FromHandle(a[0]));
    if (!l) return 0;
    std::lock_guard<std::mutex> lock(g_lock);
    auto it = l->queue.begin();
    while (it != l->queue.end() && (it->held || (a[1] && it->id != a[1]))) ++it;
    if (it == l->queue.end()) {
        for (Note& n : l->queue) n.held = false;
        return 0;
    }
    W32(a[2], it->id);
    W32(a[3], it->param);
    l->queue.erase(it);
    if (l->queue.empty()) ResetEvent(*l);
    return 1;
}

XAM_EXPORT(0x28C, XNotifyPositionUI) { return 0; }

}  // namespace kernel
