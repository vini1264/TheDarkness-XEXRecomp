#pragma once
#include <cstdint>
#include <memory>

// Anti latency: simulation starts just early enough for the GPU
namespace gpu::latency {

class FrameFence {
public:
    virtual ~FrameFence() = default;
    virtual void Wait(uint64_t value) = 0;
};

// off by default
void Enable(bool on);
void Executed();
void Submitted(const std::shared_ptr<FrameFence>& fence, uint64_t value);
void SimulationStart();

}  // namespace gpu::latency
