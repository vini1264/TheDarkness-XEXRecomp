// Save notices say "PC"
#include <cstring>
#include <string>
#include <utility>

#include "game/guest_registry.h"
#include "xdk/hle.h"

namespace {

// Latin-1, as in the string tables; the longer Italian form first
const std::pair<const char*, const char*> kPhrases[] = {
    {"your Xbox 360 console", "your PC"},                       // English
    {"\xE9teindre la console Xbox 360", "\xE9teindre le PC"},   // French
    {"die Xbox 360 Konsole", "den PC"},                         // German
    {"spegnere la tua console Xbox 360", "spegnere il tuo PC"}, // Italian
    {"spegnere la console Xbox 360", "spegnere il PC"},
    {"tu Consola Xbox 360", "tu PC"},                           // Spanish
};

}  // namespace

PPC_EXTERN_FUNC(__imp__sub_82787CC0);
PPC_FUNC(sub_82787CC0) {
    const uint32_t out = uint32_t(ctx.r[3]);
    const char* key = reinterpret_cast<const char*>(base + uint32_t(ctx.r[4]));
    const bool notice = uint32_t(ctx.r[4]) &&
                        (!std::strcmp(key, "MENU_AUTOSAVE_ICON") || !std::strcmp(key, "MENU_SAVING_LONG"));
    __imp__sub_82787CC0(ctx, base);
    if (!notice) return;
    std::string text = guest_reg::Text(base, out);
    bool changed = false;
    for (const auto& [from, to] : kPhrases) {
        size_t at = text.find(from);
        if (at == std::string::npos) continue;
        text.replace(at, std::strlen(from), to);
        changed = true;
    }
    if (!changed) return;
    const uint64_t result = ctx.r[3];
    {
        guest_reg::Guest g(ctx, base);
        g.Call(SYM_String_Destroy, out);
        g.Call(SYM_String_Make, out, g.Str(text.c_str()));
    }
    ctx.r[3] = result;
}
