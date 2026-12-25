// F3: the guest's state
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <system_error>

#include "kernel/kernel.h"

namespace kernel {
namespace {

const char* TypeName(ObjType t) {
    static const char* const kNames[] = {"event", "semaphore", "mutant", "timer", "thread",
                                         "file",  "link",      "device", "queue", "object"};
    return kNames[size_t(t)];
}

// a running thread's registers are those of its last call
void WriteThread(std::FILE* out, const Thread& t) {
    std::fprintf(out, "thread %X%s processor %u priority %d suspended %d stack %08X to %08X\n", t.id,
                 &t == Current() ? " (took this)" : "", t.processor.load(), t.priority.load(), t.suspend.load(),
                 t.stack_top - t.stack_size, t.stack_top);
    for (const ObjectRef& o : WaitsOn(t)) {
        std::fprintf(out, "  waits on %s %08X %s\n", TypeName(o->type), o->guest, o->name.c_str());
    }
    std::fprintf(out, "  lr %08X ctr %08X", uint32_t(t.ctx->lr), uint32_t(t.ctx->ctr));
    for (uint32_t i = 0; i < 32; i++) {
        if (i % 8 == 0) std::fprintf(out, "\n  r%-2u", i);
        std::fprintf(out, " %08X", uint32_t(t.ctx->r[i]));
    }
    std::fputc('\n', out);
    constexpr int kFrames = 64;
    for (const GuestFrame& f : GuestStack(*t.ctx, kFrames)) {
        std::fprintf(out, "  frame %08X returns to %08X\n", f.at, f.returns_to);
    }
}

bool Empty(uint32_t page) {
    const uint8_t* p = g_base + page;
    return p[0] == 0 && std::equal(p, p + mem::kPage - 1, p + 1);
}

// memory.txt: where each run in memory.bin starts
void WriteMemory(const std::filesystem::path& dir) {
    std::ofstream bytes(dir / "memory.bin", std::ios::binary);
    std::FILE* index = _wfopen((dir / "memory.txt").c_str(), L"w");
    if (!index) return;
    std::fprintf(index, "address size offset in memory.bin, big endian, zero pages left out\n");
    uint64_t offset = 0;
    auto save = [&](uint32_t va, uint32_t size) {
        std::fprintf(index, "%08X %08X %09llX\n", va, size, static_cast<unsigned long long>(offset));
        bytes.write(reinterpret_cast<const char*>(g_base + va), size);
        offset += size;
    };
    mem::EachCommitted([&](uint32_t va, uint32_t size) {
        uint32_t held = 0;  // bytes before the page not saved yet
        for (uint32_t at = 0; at < size; at += mem::kPage) {
            if (!Empty(va + at)) {
                held += mem::kPage;
                continue;
            }
            if (held) save(va + at - held, held);
            held = 0;
        }
        if (held) save(va + size - held, held);
    });
    std::fclose(index);
}

}  // namespace

void WriteState(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (std::FILE* out = _wfopen((dir / "threads.txt").c_str(), L"w")) {
        for (const ThreadRef& t : Threads()) {
            if (t->ctx) WriteThread(out, *t);
        }
        std::fclose(out);
    }
    WriteMemory(dir);
    LOGR("capture: guest threads and memory into %ls", dir.c_str());
}

}  // namespace kernel
