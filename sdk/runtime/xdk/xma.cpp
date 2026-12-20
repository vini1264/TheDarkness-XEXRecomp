#include "xdk/hle.h"

#ifdef SUB_Xma_LatchContextArray
// XMA context array register: no array on the host
PPC_FUNC(GUEST(Xma_LatchContextArray)) {
    (void)ctx;
    (void)base;
}
#endif
