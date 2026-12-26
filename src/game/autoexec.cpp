// autoexec.txt beside the exe: console commands run at every start
#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "game/console.h"
#include "game/guest_registry.h"
#include "xdk/hle.h"

namespace {

constexpr size_t kLongest = 250;  // guest_reg::Text reads up to 256

uint32_t g_console = 0;
bool g_applying = false;
bool g_started = false;
std::vector<std::string> g_sent;  // names of the commands the game just ran
std::vector<std::string> g_lines;

std::string Trim(const std::string& s) {
    size_t from = s.find_first_not_of(" \t\r");
    return from == std::string::npos ? "" : s.substr(from, s.find_last_not_of(" \t\r") - from + 1);
}

std::string Name(const std::string& line) {
    std::string name = line.substr(0, line.find_first_of(" \t(;"));
    for (char& c : name) c = char(std::tolower(uint8_t(c)));
    return name;
}

void Read() {
    std::ifstream file(app::ExeDir() / "autoexec.txt");
    std::string line;
    for (bool first = true; std::getline(file, line); first = false) {
        if (first && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
        line = Trim(line);
        if (line.empty() || line[0] == '#' || line.starts_with("//")) continue;
        if (line.size() > kLongest) {
            LOGR("autoexec: line too long, skipped: %.40s...", line.c_str());
            continue;
        }
        g_lines.push_back(line);
    }
}

void Run(PPCContext& ctx, uint8_t* base) {
    bool all = !std::exchange(g_started, true);
    if (all) Read();
    for (const std::string& line : g_lines) {
        if (!all && std::find(g_sent.begin(), g_sent.end(), Name(line)) == g_sent.end()) continue;
        bool ran = console::Type(ctx, base, g_console, line.c_str());
        if (all) LOGR("autoexec: %s%s", line.c_str(), ran ? "" : " (not a command, or its arguments wrong)");
    }
}

}  // namespace

// a command the game runs itself
PPC_EXTERN_FUNC(__imp__sub_82782E28);
PPC_FUNC(sub_82782E28) {
    g_console = uint32_t(ctx.r[3]);
    if (g_applying) g_sent.push_back(Name(guest_reg::Text(base, uint32_t(ctx.r[4]))));
    __imp__sub_82782E28(ctx, base);
}

// The game sends its options at boot, with the profile and at each change: the
// file runs whole after the first, then only the lines the game wrote over
PPC_EXTERN_FUNC(__imp__sub_820E5730);
PPC_FUNC(sub_820E5730) {
    g_sent.clear();
    g_applying = true;
    __imp__sub_820E5730(ctx, base);
    g_applying = false;
    if (!g_sent.empty()) Run(ctx, base);
}
