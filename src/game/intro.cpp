// Skip intro: boot straight to the main menu.
#include "game/options.h"

#include "xdk/hle.h"

namespace options {

bool skip_intro = false;

}  // namespace options

// Boot script 'intro' becomes 'main'
PPC_EXTERN_FUNC(__imp__sub_821F86A8);
PPC_FUNC(sub_821F86A8) {
    if (options::skip_intro && uint32_t(ctx.lr) == SYM_Intro_ScriptReturn && uint32_t(ctx.r[4]) == SYM_Intro_Script)
        ctx.r[4] = SYM_Intro_MainScript;
    __imp__sub_821F86A8(ctx, base);
}
