// GPU time of this process, as Task Manager counts it
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <utility>
#include <vector>

#include "app/app.h"

namespace app {

namespace {

using Query = NTSTATUS(APIENTRY*)(const D3DKMT_QUERYSTATISTICS*);

struct Node {
    LUID adapter;
    ULONG index;
    int64_t last = 0;  // 100 ns
};

Query QueryStatistics() {
    static const auto query = reinterpret_cast<Query>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"gdi32.dll"), "D3DKMTQueryStatistics")));
    return query;
}

std::vector<Node> Nodes() {
    std::vector<Node> nodes;
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (!QueryStatistics() || FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return nodes;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; i++) {
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        D3DKMT_QUERYSTATISTICS q{};
        q.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
        q.AdapterLuid = desc.AdapterLuid;
        if (QueryStatistics()(&q) < 0) continue;
        for (ULONG n = 0; n < q.QueryResult.AdapterInformation.NodeCount; n++) nodes.push_back({desc.AdapterLuid, n});
    }
    return nodes;
}

}  // namespace

double TakeGpuMs() {
    static std::vector<Node> nodes = Nodes();
    static bool primed = false;
    int64_t busiest = -1;
    for (Node& n : nodes) {
        D3DKMT_QUERYSTATISTICS q{};
        q.Type = D3DKMT_QUERYSTATISTICS_PROCESS_NODE;
        q.AdapterLuid = n.adapter;
        q.hProcess = GetCurrentProcess();
        q.QueryProcessNode.NodeId = n.index;
        if (QueryStatistics()(&q) < 0) continue;
        int64_t now = q.QueryResult.ProcessNodeInformation.RunningTime.QuadPart;
        busiest = std::max(busiest, now - n.last);
        n.last = now;
    }
    if (!std::exchange(primed, true)) return 0;
    return busiest < 0 ? -1 : busiest / 1e4;
}

}  // namespace app
