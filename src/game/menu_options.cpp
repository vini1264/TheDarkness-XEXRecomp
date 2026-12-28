// The mouse on the menus' options and sliders
#include "game/options.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "game/guest_registry.h"

namespace menu_options {
namespace {

constexpr uint32_t kChildren = 0x0C, kFlags = 0x50, kStatus = 0x54, kRect = 0x80, kGroup = 0xB0;
constexpr uint32_t kFocusable = 4, kHidden = 8;
constexpr uint32_t kOption = 0x198, kMax = 0x1A8, kMin = 0x1AC, kSteps = 0x1B0;

std::atomic<uint32_t> g_pressed{0};
std::atomic<float> g_part{-1};  // of the slider, -1 for the next choice

float LoadFloat(uint32_t va) {
    uint32_t u = kernel::R32(va);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int32_t Rect(uint32_t window, uint32_t side) { return int32_t(kernel::R32(window + kRect + side * 4)); }

template <typename F>
uint32_t FindChild(uint32_t window, F&& match) {
    if (!window || (kernel::R32(window + kStatus) & kHidden)) return 0;
    uint32_t list = kernel::R32(window + kChildren);
    uint32_t count = list ? kernel::R32(list + 4) : 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t child = kernel::R32(kernel::R32(list + 0x18) + i * 4);
        if (uint32_t found = FindChild(child, match)) return found;
    }
    return match(window) ? window : 0;
}

bool IsOption(uint32_t window) { return kernel::R32(window) == SYM_Window_OptionButton; }

uint32_t Slider(uint8_t* base, uint32_t window, uint32_t option) {
    std::string group = guest_reg::Text(base, option + kGroup);
    if (group.empty()) return 0;
    return FindChild(window, [&](uint32_t w) {
        return kernel::R32(w) == SYM_Window_OptionMeter && guest_reg::Text(base, w + kGroup) == group;
    });
}

// a whole step, as the arrows give
float Part(uint32_t slider, uint32_t steps, double x) {
    constexpr double kHalfCell = 16;  // the skull's middle, at both ends
    double left = Rect(slider, 0) + kHalfCell, right = Rect(slider, 2) - kHalfCell;
    if (right <= left) return 0;
    double part = std::clamp((x - left) / (right - left), 0.0, 1.0);
    return float(std::round(part * steps) / steps);
}

}  // namespace

uint32_t At(uint32_t window, double x, double y) {
    return FindChild(window, [&](uint32_t w) {
        if (!(kernel::R32(w + kFlags) & kFocusable) || !IsOption(w)) return false;
        return x >= Rect(w, 0) && x < Rect(w, 2) && y >= Rect(w, 1) && y < Rect(w, 3);
    });
}

bool Focused(uint32_t window) {
    return FindChild(window, [](uint32_t w) { return IsOption(w) && (kernel::R32(w + kStatus) & 1); }) != 0;
}

bool Aim(uint8_t* base, uint32_t window, uint32_t option, double x) {
    uint32_t steps = kernel::R32(option + kSteps);
    uint32_t slider = steps > 1 ? Slider(base, window, option) : 0;
    float part = slider ? Part(slider, steps, x) : -1;
    bool changed = g_part.exchange(part) != part;
    return g_pressed.exchange(option) != option || changed;
}

bool Drags(uint8_t* base, uint32_t window, uint32_t option) {
    return kernel::R32(option + kSteps) > 1 && Slider(base, window, option);
}

}  // namespace menu_options

// A click's place on an option in f0: the game halves the cursor's x
void OptionClick(PPCContext& ctx, uint8_t* base) {
    using namespace menu_options;
    uint32_t option = uint32_t(ctx.r[21]);
    if (option != g_pressed) return;
    float part = g_part;
    int steps = int(kernel::R32(option + kSteps));
    if (part < 0 && steps > 0) {
        std::string name = guest_reg::Text(base, option + kOption);
        uint32_t registry = key_binds::Options();
        if (!registry || name.rfind("OPT\\", 0) != 0) return;
        double value = 0, min = LoadFloat(option + kMin), max = LoadFloat(option + kMax);
        {
            guest_reg::Guest g(ctx, base);
            if (uint32_t node = g.Find(registry, name.c_str() + 4)) value = g.GetFloat(node);
        }
        int chosen = max != min ? int(std::lround((value - min) / (max - min) * steps)) : 0;
        part = float(chosen >= steps ? 0 : chosen + 1) / float(steps);
    }
    if (part >= 0) ctx.f[0] = part;
}
