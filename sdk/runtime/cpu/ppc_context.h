#pragma once
#include <cstdint>

// Byte-reversed: guest element i of n is host lane n-1-i
typedef uint8_t PPCVec __attribute__((vector_size(16)));

struct PPCCr {
    bool lt;
    bool gt;
    bool eq;
    bool so;
};

struct PPCContext;
using PPCFunc = void(PPCContext& __restrict ctx, uint8_t* base);

struct alignas(64) PPCContext {
    uint64_t r[32];
    double f[32];
    PPCVec v[128];
    PPCCr cr[8];
    uint64_t ctr;
    uint64_t lr;
    uint8_t xer_ca;
    uint8_t xer_ov;
    uint8_t xer_so;
    uint32_t fpscr;
    uint32_t vscr_sat;
    uint64_t msr;
    uint32_t reserve_addr;
    uint64_t reserve_value;
    PPCFunc* const* table;
    PPCFunc* const* imports;
    uint32_t thread_handle;
    void* host;
};

struct PPCFuncMapping {
    uint32_t guest;
    PPCFunc* host;
    PPCFunc* body;
};

struct PPCImport {
    const char* library;
    uint32_t ordinal;
};

// A place in a function where an exception can go on
struct PPCResumePoint {
    uint32_t at;
    uint32_t function;
    PPCFunc* body;
    PPCFunc* resume;
};

extern "C" const PPCFuncMapping PPCFuncMappings[];
extern "C" const PPCImport PPCImports[];
extern "C" const uint32_t PPCCodeBase;
extern "C" const uint32_t PPCCodeEnd;
extern "C" const uint32_t PPCImageBase;
extern "C" const uint32_t PPCImageEnd;
extern "C" const uint32_t PPCEntryPoint;
extern "C" PPCFunc* const PPCBodies[];
extern "C" const uint8_t PPCExactCallees[];  // must not be overridden
extern "C" const PPCResumePoint PPCResumePoints[];  // in address order, at 0 at the end
extern "C" const uint32_t PPCSymbols[];
extern "C" const char PPCSymbolsKey[];
extern "C" const char PPCUpdate[];
extern "C" const uint32_t PPCLayout[];
