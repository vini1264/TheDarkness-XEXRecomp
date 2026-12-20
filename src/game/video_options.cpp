#include "game/options.h"

#include "xdk/hle.h"

namespace options {

bool motion_blur = false;

}  // namespace options

// Motion blur: engine flag 0x40 skips the pass
PPC_EXTERN_FUNC(__imp__sub_825E91D8);
PPC_FUNC(sub_825E91D8) {
    uint32_t flags = uint32_t(ctx.r[3]) + 1192;
    uint32_t v = kernel::R32(flags);
    kernel::W32(flags, options::motion_blur ? v & ~0x40u : v | 0x40u);
    __imp__sub_825E91D8(ctx, base);
}
