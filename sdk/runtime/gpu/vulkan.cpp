// Vulkan renderer
#include "gpu/backend.h"
#include "gpu/backend_common.h"
#include "gpu/capture.h"
#include "gpu/compiler.h"
#include "gpu/hooks_common.h"
#include "gpu/latency.h"
#include "gpu/memexport.h"
#include "gpu/recipes.h"
#include "gpu/render_hooks.h"
#include "gpu/screenshot.h"
#include "gpu/shaders.h"
#include "gpu/still_buffers.h"
#include "gpu/texturedumper.h"
#include "gpu/volumes.h"
#include "gpu/video_memory.h"
#include "gpu/vulkan_api.h"
#include "gpu/xenos_format.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "app/app.h"
#include "backends/imgui_impl_vulkan.h"
#include "backends/imgui_impl_win32.h"
#include "core/diag.h"
#include "core/log.h"
#include "imgui.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

constexpr int kFrames = 3;  // frames in flight, as the D3D renderers
constexpr VkDeviceSize kDataChunk = 32ull << 20;
constexpr VkDeviceSize kConstChunk = 8ull << 20;
constexpr VkDeviceSize kStageChunk = 16ull << 20;
constexpr uint32_t kDrawData = 16u << 20;
constexpr uint32_t kDrawConsts = 64u << 10;
constexpr VkDeviceSize kBlockBytes = 64ull << 20;
constexpr uint32_t kTitleTargets = 4;
constexpr uint32_t kColorSlots = kTitleTargets;
constexpr uint32_t kVsTextures = 16;
constexpr uint32_t kPsTextures = 32;
constexpr uint32_t kConstBytes = 256 * 16;
constexpr uint32_t kEdramTiles = 2048;
constexpr uint32_t kTileRows = 16;
constexpr uint32_t kSetsPerPool = 1024;
// streams read in place from physical memory
struct DirectStream {
    uint32_t pa = 0;
    uint32_t bytes = 0;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint64_t since = 0;
    uint32_t rewrites = 0;
    bool watched = false;
};
constexpr uint64_t kDirectFrames = 2;
constexpr uint32_t kDirectRewrites = 2;
constexpr uint64_t kPageRewrites = 8;  // the title fills such a page anew each frame
constexpr uint32_t kLanes = 9;  // twice the 4-core host's threads, so a late lane takes fewer
constexpr size_t kLaneDraws = 32;  // 32 beat 64 and 128
constexpr VkDeviceSize kLaneDataChunk = 8ull << 20;
constexpr VkDeviceSize kLaneConstChunk = 2ull << 20;
constexpr uint32_t kPassBuffers = 2;
constexpr uint32_t kPassViews = 9;
constexpr uint32_t kPassSamplers = 2;
constexpr uint32_t kQueries = 16384;
constexpr VkFormat kSwapFormat = VK_FORMAT_B8G8R8A8_UNORM;
constexpr VkFormat kHdr10Format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
constexpr VkFormat kOutFrameFormat = VK_FORMAT_R16G16B16A16_UNORM;  // the frame before HDR10 encodes it
constexpr VkFormat kDepthFormat = kVulkanDepthFormat;
constexpr VkImageLayout kAttachment = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout kReadOnly = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
constexpr VkImageLayout kCopySource = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
constexpr VkImageLayout kCopyDest = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
constexpr VkMemoryPropertyFlags kHostWrite = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kHostRead = kHostWrite | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr VkBufferUsageFlags kChunkUsage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
constexpr VkImageUsageFlags kTextureUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags kTargetUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkColorComponentFlags kAllChannels =
    VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
constexpr VkPipelineStageFlags2 kShaderStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr uint32_t kIdentitySwizzle = 0 | 1 << 3 | 2 << 6 | 3 << 9;
constexpr uint32_t kRedBlueSwizzle = 2 | 1 << 3 | 0 << 6 | 3 << 9;

// set 0: constant buffers by b register
constexpr uint32_t kDrawBuffers = 7;
constexpr uint32_t kCbFloats = 0;
constexpr uint32_t kCbFlow = 1;
constexpr uint32_t kCbDraw = 2;
constexpr uint32_t kCbFetch = 3;
constexpr uint32_t kCbPsFloats = kSpirvPixelFloats;
constexpr VkDeviceSize kCbRange[kDrawBuffers] = {kConstBytes, 256, 1024, 512, kConstBytes, 256, kConstBytes};
static_assert(sizeof(FlowConstants) <= 256 && sizeof(DrawConstants) <= 1024 && 32 * sizeof(VertexFetchConstant) <= 512);

VkFormat Vk(DXGI_FORMAT f) {
    switch (f) {
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_R8G8B8A8_TYPELESS: return VK_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return VK_FORMAT_R8G8B8A8_SRGB;
        case DXGI_FORMAT_R8G8B8A8_SNORM: return VK_FORMAT_R8G8B8A8_SNORM;
        case DXGI_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R10G10B10A2_UNORM: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        case DXGI_FORMAT_R8_UNORM: return VK_FORMAT_R8_UNORM;
        case DXGI_FORMAT_R8_SNORM: return VK_FORMAT_R8_SNORM;
        case DXGI_FORMAT_R8G8_UNORM: return VK_FORMAT_R8G8_UNORM;
        case DXGI_FORMAT_R8G8_SNORM: return VK_FORMAT_R8G8_SNORM;
        case DXGI_FORMAT_R16_UNORM: return VK_FORMAT_R16_UNORM;
        case DXGI_FORMAT_R16_SNORM: return VK_FORMAT_R16_SNORM;
        case DXGI_FORMAT_R16_FLOAT: return VK_FORMAT_R16_SFLOAT;
        case DXGI_FORMAT_R16G16_UNORM: return VK_FORMAT_R16G16_UNORM;
        case DXGI_FORMAT_R16G16_SNORM: return VK_FORMAT_R16G16_SNORM;
        case DXGI_FORMAT_R16G16_FLOAT: return VK_FORMAT_R16G16_SFLOAT;
        case DXGI_FORMAT_R16G16B16A16_UNORM: return VK_FORMAT_R16G16B16A16_UNORM;
        case DXGI_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case DXGI_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
        case DXGI_FORMAT_R32_UINT: return VK_FORMAT_R32_UINT;
        case DXGI_FORMAT_R32G32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
        case DXGI_FORMAT_R32G32_UINT: return VK_FORMAT_R32G32_UINT;
        case DXGI_FORMAT_R32G32B32_FLOAT: return VK_FORMAT_R32G32B32_SFLOAT;
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case DXGI_FORMAT_R32G32B32A32_UINT: return VK_FORMAT_R32G32B32A32_UINT;
        case DXGI_FORMAT_BC1_UNORM: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case DXGI_FORMAT_BC2_UNORM: return VK_FORMAT_BC2_UNORM_BLOCK;
        case DXGI_FORMAT_BC3_UNORM: return VK_FORMAT_BC3_UNORM_BLOCK;
        case DXGI_FORMAT_BC4_UNORM: return VK_FORMAT_BC4_UNORM_BLOCK;
        case DXGI_FORMAT_BC4_SNORM: return VK_FORMAT_BC4_SNORM_BLOCK;
        case DXGI_FORMAT_BC5_UNORM: return VK_FORMAT_BC5_UNORM_BLOCK;
        case DXGI_FORMAT_BC5_SNORM: return VK_FORMAT_BC5_SNORM_BLOCK;
        case DXGI_FORMAT_BC7_UNORM: return VK_FORMAT_BC7_UNORM_BLOCK;
        default: return VK_FORMAT_UNDEFINED;
    }
}

// per texel, or per 4x4 block
uint32_t TexelBytes(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_SNORM: return 1;
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_SFLOAT: return 2;
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC4_SNORM_BLOCK: return 8;
        case VK_FORMAT_R32G32B32_SFLOAT: return 12;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
        case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK: return 16;
        default: return 4;
    }
}

bool BlockFormat(VkFormat f) { return f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK; }

// console compare functions are Vulkan's; depth mostly stored reversed
VkCompareOp Compare(uint32_t f) { return VkCompareOp(f & 7); }
VkCompareOp DepthCompare(uint32_t f) {
    if (g_title_depth) return Compare(f);
    static const uint8_t kSwap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return Compare(kSwap[f & 7]);
}

VkBlendFactor BlendFactor(uint32_t f) {
    switch (f) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 4: return VK_BLEND_FACTOR_SRC_COLOR;
        case 5: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 6: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 7: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 8: return VK_BLEND_FACTOR_DST_COLOR;
        case 9: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 10: return VK_BLEND_FACTOR_DST_ALPHA;
        case 11: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 12: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 13: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case 14: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
        case 15: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        case 16: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp BlendOp(uint32_t f) {
    switch (f) {
        case 1: return VK_BLEND_OP_SUBTRACT;
        case 2: return VK_BLEND_OP_MIN;
        case 3: return VK_BLEND_OP_MAX;
        case 4: return VK_BLEND_OP_REVERSE_SUBTRACT;
        default: return VK_BLEND_OP_ADD;
    }
}

VkStencilOp StencilOp(uint32_t f) { return VkStencilOp(f & 7); }

VkSamplerAddressMode AddressMode(uint32_t clamp, bool mirror_once) {
    switch (clamp) {
        case 0: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case 1: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3:
        case 5:
        case 7:
            if (mirror_once) return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
            return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 6: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

// 0-3 component, 4 zero, 5 one
VkComponentSwizzle Component(uint8_t s) {
    switch (s) {
        case 0: return VK_COMPONENT_SWIZZLE_R;
        case 1: return VK_COMPONENT_SWIZZLE_G;
        case 2: return VK_COMPONENT_SWIZZLE_B;
        case 3: return VK_COMPONENT_SWIZZLE_A;
        case 4: return VK_COMPONENT_SWIZZLE_ZERO;
        default: return VK_COMPONENT_SWIZZLE_ONE;
    }
}

// 3 bits a component
uint32_t Swizzle(const xenos::TextureFetch& t) {
    return uint32_t(t.swizzle[0]) | uint32_t(t.swizzle[1]) << 3 | uint32_t(t.swizzle[2]) << 6 |
           uint32_t(t.swizzle[3]) << 9;
}

VkComponentMapping Mapping(uint32_t swizzle) {
    return {Component(uint8_t(swizzle & 7)), Component(uint8_t(swizzle >> 3 & 7)), Component(uint8_t(swizzle >> 6 & 7)),
            Component(uint8_t(swizzle >> 9 & 7))};
}

VkRect2D Rect2D(const RECT& r) {
    int32_t x = std::max<int32_t>(r.left, 0);
    int32_t y = std::max<int32_t>(r.top, 0);
    uint32_t w = uint32_t(std::max<int32_t>(r.right - x, 0));
    uint32_t h = uint32_t(std::max<int32_t>(r.bottom - y, 0));
    return {{x, y}, {w, h}};
}

VkSampleCountFlagBits SampleBits(uint32_t samples) { return VkSampleCountFlagBits(std::max(samples, 1u)); }

bool HasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    auto named = [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; };
    return std::any_of(list.begin(), list.end(), named);
}

struct Allocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint8_t* map = nullptr;
    int block = -1;
};

// device memory in blocks, first fit
class Memory {
public:
    void Init(VkPhysicalDevice pd, VkDevice dev) {
        vkGetPhysicalDeviceMemoryProperties(pd, &props_);
        dev_ = dev;
    }
    bool Allocate(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, bool linear, Allocation& out);
    void Free(Allocation& a);
    void Release();

private:
    struct Block {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        uint32_t type = 0;
        bool linear = false;
        bool own = false;
        Ranges free;
    };
    int Type(uint32_t bits, VkMemoryPropertyFlags want) const;
    int NewBlock(uint32_t type, VkDeviceSize size, bool linear, bool own);

    VkDevice dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties props_{};
    std::vector<Block> blocks_;
};

int Memory::Type(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < props_.memoryTypeCount; i++) {
        if ((bits >> i & 1) && (props_.memoryTypes[i].propertyFlags & want) == want) return int(i);
    }
    return -1;
}

int Memory::NewBlock(uint32_t type, VkDeviceSize size, bool linear, bool own) {
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = size;
    ai.memoryTypeIndex = type;
    Block b;
    if (vkAllocateMemory(dev_, &ai, nullptr, &b.memory) != VK_SUCCESS) return -1;
    if (props_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        void* p = nullptr;
        vkMapMemory(dev_, b.memory, 0, VK_WHOLE_SIZE, 0, &p);
        b.map = static_cast<uint8_t*>(p);
    }
    b.type = type;
    b.linear = linear;
    b.own = own;
    if (!own) b.free = Ranges(size);
    auto empty = std::find_if(blocks_.begin(), blocks_.end(), [](const Block& o) { return !o.memory; });
    if (empty != blocks_.end()) {
        *empty = std::move(b);
        return int(empty - blocks_.begin());
    }
    blocks_.push_back(std::move(b));
    return int(blocks_.size() - 1);
}

bool Memory::Allocate(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, bool linear, Allocation& out) {
    int type = Type(r.memoryTypeBits, want);
    if (type < 0) return false;
    bool own = r.size > kBlockBytes / 2;
    VkDeviceSize at = 0;
    int index = -1;
    for (size_t i = 0; !own && i < blocks_.size(); i++) {
        Block& b = blocks_[i];
        bool fits = b.memory && !b.own && b.type == uint32_t(type) && b.linear == linear;
        if (fits && b.free.Take(r.size, r.alignment, at)) {
            index = int(i);
            break;
        }
    }
    if (index < 0) {
        index = NewBlock(uint32_t(type), own ? r.size : kBlockBytes, linear, own);
        if (index < 0) return false;
        if (!own && !blocks_[size_t(index)].free.Take(r.size, r.alignment, at)) return false;
    }
    Block& b = blocks_[size_t(index)];
    out = {b.memory, at, r.size, b.map ? b.map + at : nullptr, index};
    return true;
}

// freed ranges join their neighbours
void Memory::Free(Allocation& a) {
    if (a.block < 0) return;
    Block& b = blocks_[size_t(a.block)];
    if (!b.own) b.free.Give(a.offset, a.size);
    if (b.own || b.free.AllFree()) {
        vkFreeMemory(dev_, b.memory, nullptr);
        b = Block{};
    }
    a = {};
}

void Memory::Release() {
    for (Block& b : blocks_) {
        if (b.memory) vkFreeMemory(dev_, b.memory, nullptr);
    }
    blocks_.clear();
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    Allocation mem;
    VkDeviceSize size = 0;
};

struct ImageDesc {
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t w = 1;
    uint32_t h = 1;
    VkImageUsageFlags usage = kTextureUsage;
    uint32_t depth = 1;
    uint32_t levels = 1;
    uint32_t layers = 1;
    bool cube = false;
    uint32_t samples = 1;
    bool mutable_format = false;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView attach = VK_NULL_HANDLE;
    std::vector<VkImageView> layers;
    Allocation mem;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t depth = 1;
    uint32_t levels = 1;
    uint32_t layer_count = 1;
    uint32_t samples = 1;
    // made on demand
    std::unordered_map<uint64_t, VkImageView> swizzled;
};

struct Garbage {
    std::vector<Image> images;
    std::vector<Buffer> buffers;
    std::vector<VkImageView> views;
};

struct Alloc {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    uint8_t* cpu = nullptr;
};

struct Target : TargetBase {
    Image img;
    VkFormat attach_format = VK_FORMAT_R8G8B8A8_UNORM;  // fmt's
    VkFormat read = VK_FORMAT_UNDEFINED;
    VkImageView read_view = VK_NULL_HANDLE;
};

// the hooks' picture, owned or lent
struct Pic : Picture {
    Image* img = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView attach = VK_NULL_HANDLE;  // null when passes may only read it
    Image own;
    // ReadTexel's copies, a submit each, 0 for none
    Buffer texel[kFrames];
    uint64_t value[kFrames] = {};
    uint32_t next = 0;
};

// by PassBlend
constexpr VkBlendFactor kPassSrc[] = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC_ALPHA,
                                      VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE};
constexpr VkBlendFactor kPassDest[] = {VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                                       VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_SRC_COLOR,
                                       VK_BLEND_FACTOR_ONE};

struct Texture {
    Image img;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    bool cube = false;
    bool volume = false;
    uint8_t flags = 0;  // RenderHooks::Decoded's
    uint64_t hash = 0;
    uint64_t checked = ~0ull;
    xenos::TextureFetch guest;
    std::vector<xenos::Level> guest_levels;
    uint64_t next_hash = 0;
    uint64_t hashed_for = ~0ull;
    std::atomic<uint32_t> next_state = 0;
    uint32_t stable = 0;
    bool watched = false;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint64_t pack_key = 0;
    uint32_t pack_gen = 0;
    Texture* swap = nullptr;
};

enum HashState : uint32_t { kHashWaiting, kHashTaken, kHashDone };

struct Resolved {
    Image img;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0;
    uint32_t height = 0;
    float scale = 1;
    uint32_t faces = 1;
    uint32_t levels = 1;
    bool half_centres = false;
    int32_t copied = -1;
    uint32_t guest_bytes = 0;  // of the console's texture
    uint64_t written = 0;      // resolves_ at its last resolve or copy
    uint64_t used = 0;         // presents_ when last written or read
};

constexpr uint32_t kReadSlots = 4;

// CPU-read texture: resolves copied back to guest memory
struct CpuRead {
    uint32_t fetch[6] = {};
    Buffer staging[kReadSlots];
    uint64_t value[kReadSlots] = {};
    float scale[kReadSlots] = {};
    uint32_t row[kReadSlots] = {};
    uint32_t next = 0;
};

// GPU writes, CPU reads in place
struct Exports {
    ExportStream stream;
    Buffer buffer;
    bool pending = false;  // drawn to since its elements went to guest memory
};

struct Variant {
    ShaderInfo info;
    std::vector<uint8_t> spirv;
    std::atomic<bool> building{false};
    VkShaderModule module = VK_NULL_HANDLE;
    const Shader* source = nullptr;
    ShaderOptions opt;
    uint64_t key = 0;  // its SPIR-V's hash, which pipelines are kept by
};

struct SpirvShader final : ShaderHost {
    std::unordered_map<uint64_t, std::unique_ptr<Variant>> variants;
};

SpirvShader& Host(const Shader* s) { return static_cast<SpirvShader&>(*s->host[size_t(ShaderTarget::Spirv)]); }

void BuildVariant(Variant& v, const std::string& hlsl, const wchar_t* profile) {
    if (!CompileHlsl(hlsl, profile, v.spirv, ShaderTarget::Spirv)) v.spirv.clear();
    v.key = Hash64(v.spirv.data(), v.spirv.size());
    v.building.store(false, std::memory_order_release);
}

struct StateKey {
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t color_control = 0;
    uint32_t depth_control = 0;
    uint32_t stencil = 0;
    uint32_t su_mode = 0;
    float poly_offset[2] = {};
};

struct PipelineKey {
    uint64_t vs = 0;  // the variants' keys
    uint64_t ps = 0;
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t alpha_to_coverage = 0;
    VkFormat colors[kColorSlots] = {};
    VkFormat depth = VK_FORMAT_UNDEFINED;
    uint32_t samples = 1;
    uint32_t topology = 0;
    uint32_t wireframe = 0;
};
static_assert(sizeof(PipelineKey) == 72, "hashed and recorded as bytes: no padding");

// alive false: the renderer goes, waits for a build
struct PipelineBuilds {
    std::shared_mutex lock;
    bool alive = true;
    std::mutex done_lock;
    std::vector<std::pair<uint64_t, VkPipeline>> done;
    std::atomic<bool> ready{false};
};

// the pipelines of an MSAA to come
struct PipelinesAhead {
    struct Making {
        PipelineKey key;
        const std::vector<uint8_t>* vs;  // in set
        const std::vector<uint8_t>* ps;
    };
    uint32_t msaa_set = 0;
    uint32_t msaa = 1;
    Recipes::Set set;
    std::vector<Making> making;
    std::atomic<size_t> left{0};
    std::atomic<bool> cancel{false};
    std::atomic<bool> done{false};
};

// reused once the frame's fence passes
struct ChunkRing {
    VkDeviceSize size = 0;
    std::vector<Buffer> chunks;
    size_t at = 0;
    VkDeviceSize used = 0;
};

// fenced draws: guest memory stays put until the fence passes
constexpr size_t kKeptUploads = 4096;

struct KeptVertices {
    const uint8_t* data = nullptr;
    uint64_t first = 0;
    uint64_t end = 0;
    uint64_t epoch = 0;
    uint32_t offset = 0;
};

struct KeptIndices {
    const uint8_t* data = nullptr;
    uint32_t count = 0;
    uint32_t format = 0;
    uint64_t epoch = 0;
    uint32_t offset = 0;
    uint32_t min = 0;
    uint32_t max = 0;
};

size_t KeptSlot(const void* data, uint64_t a, uint64_t b) {
    uint64_t h = (uint64_t(reinterpret_cast<uintptr_t>(data)) + a * 31 + b) * 0x9E3779B97F4A7C15ull;
    return size_t(h >> 52) & (kKeptUploads - 1);
}

// passes: a strip of four over the viewport
const char* kPassHlsl = R"(
cbuffer P : register(b0) {
    float4 rect;
    float4 opts;
    uint4 swz;
    float4 colour;
    float4 ints;
    float4 mix[3];
#if FILTER
    float4 ramp[256];  // the display's lookup per channel in xyz, shown frames only
#endif
};
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2(id & 1, id >> 1);
    o.p = float4(t.x * 2 - 1, 1 - t.y * 2, 0, 1);
    o.uv = rect.xy + t * rect.zw;
    return o;
}
float4 Swizzle(float4 v) {
    float c[6] = {v.x, v.y, v.z, v.w, 0, 1};
    uint m = swz.x;
    return float4(c[m & 7], c[(m >> 3) & 7], c[(m >> 6) & 7], c[(m >> 9) & 7]);
}
#if MS
Texture2DMS<float4> img : register(t0);
#else
Texture2D<float4> img : register(t0);
SamplerState ls : register(s0);
#endif
float4 resolve(O i) : SV_Target {
    int2 at = int2(i.uv);
#if MS
    float4 c = 0;
    for (uint s = 0; s < uint(opts.x); s++) c += img.Load(at, s);
    c /= opts.x;
#elif FILTER
    float4 c = Shown(img, ls, i.uv);
#else
    float4 c = img.Load(int3(at, 0));
#endif
    // depth, below 0 held as the title's, above reversed
    c = opts.y > 0 ? 1 - c.xxxx : opts.y < 0 ? c.xxxx : c;
    // a 20e4 depth texture keeps 20 mantissa bits, below 2^-14 steps of 2^-34; the console's copy cuts the rest
    float denormal = floor(c.x * 17179869184.0) / 17179869184.0;
    if (abs(opts.y) > 1) c = c.x < 0.00006103515625 ? denormal : asfloat(asuint(c.x) & 0xFFFFFFF8u);
    c.rgb *= opts.z != 0 ? opts.z : 1;
    c *= opts.w != 0 ? opts.w : 1;
    // integer texels: the raw value in the format's range, times the fetch's exponent adjust
    if (ints.z != 0) c = round(clamp(c, ints.x, ints.y)) * ints.z;
    c = Swizzle(c);
#if FILTER
    // a colour matrix on the frame's linear colour, FrameColour's rows
    float3x3 m = float3x3(mix[0].xyz, mix[1].xyz, mix[2].xyz);
    if (mix[0].w > 0) c.rgb = pow(saturate(mul(m, pow(saturate(c.rgb), 2.2))), 1 / 2.2);
    float3 at8 = saturate(c.rgb) * 255;
    uint3 lo = uint3(at8);
    uint3 hi = min(lo + 1, 255);
    float3 f = at8 - lo;
    c.r = lerp(ramp[lo.r].x, ramp[hi.r].x, f.r);
    c.g = lerp(ramp[lo.g].y, ramp[hi.g].y, f.g);
    c.b = lerp(ramp[lo.b].z, ramp[hi.b].z, f.b);
#endif
    return c;
}
#if !MS
float4 blit(O i) : SV_Target {
    int n = max(int(opts.z), 1);
    float2 px = fwidth(i.uv);
    float4 c = 0;
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) c += img.SampleLevel(ls, i.uv + px * ((float2(x, y) + 0.5) / n - 0.5), 0);
    c /= n * n;
    c.rgb *= opts.w;
    float3 l = saturate(c.rgb);
    if (opts.x > 0) c.rgb = lerp(1.055 * pow(l, 1 / 2.4) - 0.055, l * 12.92, step(l, 0.0031308));
    return float4(c.rgb, opts.y != 0 ? c.a : 1);
}
#endif
)";

struct PassConstants {
    float rect[4] = {};
    float opts[4] = {};
    uint32_t swizzle[4] = {kIdentitySwizzle};
    float colour[4] = {};
    float ints[4] = {};  // an integer resolve's range and exponent adjust (IntegerResolve)
    float mix[12] = {};  // FrameColour's rows, the shown frame only
};

enum class Pass : uint32_t { Resolve, ResolveMs, ResolveFilter, Blit, Hdr10, Count };

// XEX_PERF, logged once a second
struct Perf {
    uint32_t frames = 0;
    uint32_t draws = 0;
    uint32_t clears = 0;
    uint32_t resolves = 0;
    uint32_t tex_uploads = 0;
    uint64_t tex_bytes = 0;
    uint64_t upload_bytes = 0;
    uint32_t shaders = 0;
    uint32_t pipelines = 0;
    uint32_t sets = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
Perf g_perf;

void LogPerf() {
    Perf& p = g_perf;
    p.frames++;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - p.start).count();
    if (secs < 1) return;
    double n = p.frames;
    constexpr double kMb = 1048576.0;
    LOGR("perf: %.1f fps, %.2f ms/frame | per frame %.0f draws, %.1f resolves, %.1f clears, %.1f texture uploads "
         "%.2f MB, %.2f MB uploaded, %.0f descriptor sets | %u shaders, %u pipelines made",
         n / secs, secs * 1000 / n, p.draws / n, p.resolves / n, p.clears / n, p.tex_uploads / n,
         p.tex_bytes / n / kMb, p.upload_bytes / n / kMb, p.sets / n, p.shaders, p.pipelines);
    p = Perf{};
}

// anti latency thread waits on the timeline
struct Timeline {
    std::shared_mutex lock;
    VkDevice device = VK_NULL_HANDLE;
    VkSemaphore semaphore = VK_NULL_HANDLE;
};

class TimelineFence final : public latency::FrameFence {
public:
    explicit TimelineFence(std::shared_ptr<Timeline> t) : t_(std::move(t)) {}
    // short waits, so a leaving renderer waits at most one
    void Wait(uint64_t value) override {
        constexpr uint64_t kSlice = 2'000'000;
        for (;;) {
            std::shared_lock lock(t_->lock);
            if (!t_->device) return;
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &t_->semaphore;
            wi.pValues = &value;
            if (vkWaitSemaphores(t_->device, &wi, kSlice) != VK_TIMEOUT) return;
        }
    }

private:
    std::shared_ptr<Timeline> t_;
};

struct Use {
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
};

Use UseOf(VkImageLayout l, bool depth) {
    switch (l) {
        case kAttachment:
            if (depth) {
                return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
            }
            return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
        case kReadOnly: return {kShaderStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case kCopySource: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        case kCopyDest: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        // swap image acquire waited at colour output
        default: return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE};
    }
}

void TakeHash(Texture& tex);

class VulkanBackend final : public Backend, public PassContext {
public:
    ~VulkanBackend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Adopt(Shader& s, const std::string& hlsl) override;
    void Draw(const State& s, const DrawArgs& a) override;
    void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
               const Rect* rect) override;
    void Resolve(const State& s, const ResolveArgs& r) override;
    void Copy(const CopyArgs& c) override;
    void ReadExports(uint32_t base) override;
    void HookCommand(const State& s, uint32_t id, const float* p, uint32_t n) override;
    void Present(const uint32_t front[6]) override;
    void BeginQuery(uint32_t query) override;
    void EndQuery(uint32_t query) override;
    bool QueryResult(uint32_t query, uint32_t& samples) override;
    bool Lost() override { return lost_.load(std::memory_order_relaxed); }

    // RenderContext
    app::Renderer Api() const override { return app::Renderer::Vulkan; }
    Picture* MakePicture(uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* pixels = nullptr,
                         uint32_t pitch = 0) override;
    void ReleasePicture(Picture* p) override;
    TargetBase* FindTarget(const Edram& e, bool depth) override {
        return FindTargetIn(targets_, *hooks_, e, depth);
    }
    Picture* FindResolve(uint32_t address, uint64_t key = 0) override;
    bool RunPass(const PassInfo& p, Picture& out) override;
    bool RunPass(const PassInfo& p, TargetBase& out) override;
    std::string PixelHlsl() override;
    bool Redraw(const std::string& pixel_hlsl, Picture& out) override;
    bool ReadTexel(Picture& p, uint32_t x, uint32_t y, void* texel) override;
    void Capture(TargetBase& t, const char* tag) override;
    float Scale() const override { return scale_; }
    void GuestSize(uint32_t& w, uint32_t& h) const override {
        w = guest_w_;
        h = guest_h_;
    }
    uint64_t Presents() const override { return presents_; }

private:
    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> buffers;
        size_t used = 0;
        VkCommandBuffer upload = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> chain;
        uint64_t value = 0;
        VkSemaphore acquired = VK_NULL_HANDLE;
        ChunkRing data;
        ChunkRing consts;
        ChunkRing stage;
        std::vector<VkDescriptorPool> pools;
        size_t pool_at = 0;
        Garbage garbage;
    };

    bool CreateInstance();
    bool PickDevice();
    bool CreateDevice();
    bool CreateLayouts();
    bool CreateFrames();
    bool CreateSwapChain();
    void CreateDummies();
    void CreateSamplers();
    bool InitUi();
    static PFN_vkVoidFunction UiFunction(const char* name, void* self);
    void LoadPipelineCache();
    void PrepareAhead(uint32_t msaa_set);
    void OpenGuestMemory();
    bool host_import_ = false;
    StillBuffers still_;
    std::vector<StillDraw> batch_still_;
    Buffer still_buffer_;
    bool still_failed_ = false;
    bool still_stored_ = false;  // in the upload commands being recorded
    VkBuffer guest_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory guest_mem_ = VK_NULL_HANDLE;
    void LoadRecipes();
    void SavePipelineCache(bool wait);

    bool CreateImage(const ImageDesc& d, Image& out);
    void DestroyImage(Image& i);
    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, Buffer& out);
    void DestroyBuffer(Buffer& b);
    void Retire(Image& i);
    void Retire(Buffer& b);
    void DestroyGarbage(Garbage& g);
    Alloc Take(ChunkRing& ring, VkDeviceSize size, VkDeviceSize align, VkDeviceSize reach = 0);
    void ReserveData(VkDeviceSize size);
    VkImageView View(Image& img, VkImageViewType type, uint32_t swizzle, VkFormat format = VK_FORMAT_UNDEFINED);
    VkImageView AttachView(Image& img, uint32_t level, uint32_t layer);
    VkImageView StencilView(Image& img);

    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    VkCommandBuffer Cmd() { return t_lane_ ? t_lane_->cmd : CurrentFrame().cmd; }
    VkCommandBuffer UploadCmd() { return CurrentFrame().upload; }
    void Begin();
    VkCommandBuffer NextBuffer(VkCommandPool pool, std::vector<VkCommandBuffer>& buffers, size_t& used);
    struct Presenting {
        VkSemaphore acquired;
        VkSemaphore rendered;
    };
    void Submit(bool wait, const Presenting* p = nullptr);
    void RecycleFrame(Frame& f);
    uint64_t Completed();
    void WaitValue(uint64_t v);
    void Transition(Image& img, VkImageLayout to);
    void UploadTransition(Image& img, VkImageLayout to);
    void BeginRendering(Image* const colors[kColorSlots], const VkImageView views[kColorSlots], Image* depth,
                        uint32_t level = 0);
    void BeginRendering(Image& color, VkImageView view, uint32_t level = 0);
    void EndRendering();
    void HostBarrier();
    void SetViewport(float x, float y, float w, float h);
    VkDescriptorSet NewSet(VkDescriptorSetLayout layout);

    Target* EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height, bool title = false);
    // capped to the largest image edge
    float EdgeScale(float scale, uint32_t w, uint32_t h) const {
        return std::min(scale, float(max_size_) / float(std::max(w, h)));
    }
    bool MakeTargetImage(Target& t);
    VkImageView TargetView(Target& t);
    void DropTargets();
    Target* ColorTarget(const State& s, uint32_t i, uint32_t height, bool tested = false);
    Target* DepthTarget(const State& s, uint32_t height, bool title = false);
    uint32_t SpanTiles(const Target& t) const;
    void ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil, const RECT* rect);
    void ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil);
    void ApplySpanClear(Target& t);
    uint32_t Samples(uint32_t want);
    uint32_t HostSamples(uint32_t title) const { return title > 1 ? msaa_ : title; }

    Variant* EnsureVariant(Shader* s, const ShaderOptions& opt);
    Variant* FindVariant(Shader* s, const ShaderOptions& opt);
    void Build(Variant& v, std::string hlsl, const wchar_t* profile);
    VkShaderModule Module(Variant& v);
    VkShaderModule Module(const void* code, size_t size) const;
    bool Async() const { return app::Get().async_shaders && !cap_; }
    struct Bound;
    // the title's draw, recorded for the next start
    struct Drawn {
        const State* state;
        const StateKey* key;
        const Bound* bound;
        bool strip_cut;
    };
    VkPipeline EnsurePipeline(const PipelineKey& k, const Drawn& drawn, Variant& vs, Variant* ps);
    PipelineKey KeyOf(const RecipeState& r, uint32_t msaa) const;
    VkPipeline FindPipeline(uint64_t key, const PipelineKey& k, const Drawn& drawn, Variant& vs, Variant* ps);
    void TakeBuilt();
    VkPipeline MakePipeline(const PipelineKey& k, VkShaderModule vs, VkShaderModule ps) const;
    VkPipeline EnsurePass(Pass p, VkFormat format, uint32_t samples = 1);
    VkPipeline EnsurePassPipeline(const PassInfo& p, VkFormat format, uint32_t samples);
    // a full screen pipeline: its shaders with main as their entry
    struct PassPipeline {
        const std::string& vs;
        const std::string& ps;
        VkPrimitiveTopology topology;
        VkFormat format;
        uint32_t samples;
        PassBlend blend;
    };
    VkShaderModule PassModule(const std::string& hlsl, const wchar_t* profile);
    VkPipeline MakePassPipeline(const PassPipeline& p);

    Resolved* FindResolved(const xenos::TextureFetch& t, const TextureBinding& b, ShaderStage stage, uint32_t slot);
    void TexFlags(const State& s, const ShaderInfo& info, ShaderStage stage, uint8_t flags[32]);
    VkImageView TextureView(const TextureBinding& b, const uint32_t fetch[6], ShaderStage stage, uint32_t slot,
                            const Resolved** resolve = nullptr);
    Texture* EnsureTexture(const xenos::TextureFetch& t);
    bool MakeTexture(Texture& tex, const xenos::TextureFetch& t);
    Texture* FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t);
    void HashAhead();
    uint64_t NextHash(Texture& tex);
    void CheckBytes(Texture& tex, const xenos::TextureFetch& t);
    void UploadTexture(Texture& tex, const xenos::TextureFetch& t);
    void UploadLevel(Image& img, uint32_t layer, uint32_t level, const uint8_t* px, uint32_t pitch, size_t bytes,
                     uint32_t slices);
    void LatchPackKey(Texture& tex, const xenos::TextureFetch& t);
    void LatchPackImage(Texture& tex);
    void CreatePackTexture(Texture& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    VkSampler Sampler(const TextureBinding& b, const uint32_t fetch[6]);
    VkDescriptorSet BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots);

    struct Bound {
        uint32_t w = 0;
        uint32_t h = 0;
        float scale = 1;
        Target* rt = nullptr;
        Target* ds = nullptr;
        VkFormat colors[kColorSlots] = {};
        uint32_t samples = 1;
        Target* color[kTitleTargets] = {};  // each colour target bound
    };
    struct TargetSet {
        Image* colors[kColorSlots] = {};
        VkImageView views[kColorSlots] = {};
        Image* depth = nullptr;
    };
    bool BindTargets(const State& s, const ShaderInfo& ps, Bound& b);
    bool FindTargets(const State& s, const ShaderInfo& ps, Bound& b, TargetSet& out);
    void FillKeyStates(const State& s, float scale, StateKey& k) const;
    bool UploadIndices(const DrawArgs& a, VkPrimitiveTopology& topo, uint32_t& count, uint32_t& min, uint32_t& max);
    bool UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max);
    StillDraw PlaceStill(const DrawArgs& a, const ShaderInfo& vs);
    void StoreStill(uint32_t at, const void* bytes, uint32_t size);
    bool StillIndices(uint32_t& count, uint32_t& min, uint32_t& max);
    void UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
    void BindConstants(const State& s, DrawConstants& c, const Target* rt, uint32_t blend);
    void BindFloats(ShaderStage stage, const uint8_t* be, const uint64_t (&read)[2]);
    void BindBuffer(uint32_t slot, const void* data, uint32_t size);
    VkDescriptorSet DrawSet();
    bool DirectStreams(const DrawArgs& a, const ShaderInfo& vs);
    void SetDynamicState(const State& s, const StateKey& k, uint32_t stencil_ref, const Bound& b,
                         VkPrimitiveTopology topo);
    void Unbind();

    Resolved& EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                             uint32_t faces = 1, uint32_t levels = 1);
    void DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it);
    void DropResolved(uint32_t base);
    void ReleaseUnused();
    void DropResolvedImage(Resolved& r);
    void CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r);
    void CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst);
    void LatchCpuRead(const uint32_t fetch[6]);
    void ReadBackResolve(CpuRead& read, Resolved& from);
    void LandCpuReads();
    VkDescriptorSet ExportSet(const State& s);
    void RunPass(Pass p, Image& dst, VkImageView dst_view, VkFormat dst_format, VkImageView src,
                 const PassConstants& c, const VkViewport& vp, const RECT& scissor, uint32_t samples = 1,
                 uint32_t level = 0, const GammaRamp* ramp = nullptr);
    bool ResizeSwap();
    void SetGamma(const uint16_t* ramp) override { gamma_.Set(ramp); }
    GammaRamp gamma_;
    bool HdrWanted() const;
    void PickSwapFormat();
    bool EnsureOutTargets();
    bool Acquire(uint32_t& index);
    void BlitToSwap(VkImageView src, uint32_t swizzle, float w, float h, Image& dst);
    const Pic* HookedFrame(const xenos::TextureFetch& t);
    void DrawFront(const xenos::TextureFetch& t, const Pic* shown, Image& dst);
    void ClearSwapImage(Image& bb, float alpha = 1);
    void RenderUi(Image& dst);
    void EncodeHdr10(Image& bb);
    uint32_t CopyShot(Image& img);
    void ShowFrame(const xenos::TextureFetch& t);
    void ApplySettings();
    VkPresentModeKHR PresentMode(bool vsync) const;
    void DestroySwapImages();

    // a game's passes and pictures
    bool DrawPass(const PassInfo& p, Image& dst, VkImageView view, VkFormat format);
    Picture* Lend(TargetBase& t, bool stencil) override;
    void ReleasePictures();
    void ResetHooks();

    // a query per draw while the title counts, summed
    uint32_t BeginCountedDraw(const Target& tested);
    void EndCountedDraw(uint32_t q);

    // F3 capture
    void StartCapture();
    void FinishCapture(const xenos::TextureFetch& front);
    void CapCounts();
    bool CapStep(Target* rt);
    void CapSave(Image& src, VkImageView view, uint32_t samples, bool depth, uint32_t w, uint32_t h,
                 const std::string& name);
    void CapSave(Target& t, const std::string& name);
    void CapShader(const Shader* sh, const ShaderOptions& opt, const Variant* v);
    FILE* cap_ = nullptr;
    std::vector<std::pair<uint32_t, uint32_t>> cap_counted_;  // each draw's step and query
    std::unordered_set<const Variant*> cap_shaders_;
    std::filesystem::path cap_dir_;
    uint32_t cap_i_ = 0;
    Target* cap_rt_ = nullptr;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props_{};
    uint32_t family_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    bool device_ready_ = false;
    VkQueue queue_ = VK_NULL_HANDLE;
    Memory memory_;
    bool aniso_ = false;
    bool wireframe_ = false;
    bool mirror_once_ = false;
    bool custom_border_ = false;
    bool barycentrics_ = false;  // SV_Barycentrics, for ShaderOptions::barycentrics
    bool precise_ = false;
    bool depth_bounds_ = false;
    bool robust_ = false;
    VkDeviceSize ubo_align_ = 256;
    VkDeviceSize ssbo_align_ = 16;
    uint32_t max_size_ = 16384;

    // constants, vertex, pixel, memory exports
    VkDescriptorSetLayout draw_layouts_[4] = {};
    VkPipelineLayout draw_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout pass_set_ = VK_NULL_HANDLE;
    VkPipelineLayout pass_layout_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;

    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    std::shared_ptr<Timeline> timeline_owner_;
    std::shared_ptr<latency::FrameFence> latency_fence_;
    uint64_t value_ = 0;
    std::atomic<bool> lost_{false};
    bool started_ = false;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    std::vector<Image> swap_images_;
    std::vector<VkSemaphore> rendered_;
    VkFormat swap_format_ = kSwapFormat;
    VkColorSpaceKHR swap_space_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    // HDR10 output
    HdrDisplay hdr_;
    bool hdr_want_ = false;
    Image out_[2];
    uint32_t swap_w_ = 0;
    uint32_t swap_h_ = 0;
    bool vsync_ = true;
    bool swap_stale_ = false;
    bool present_failed_ = false;
    bool swap_copies_ = false;
    Buffer shot_;
    VkDescriptorPool ui_pool_ = VK_NULL_HANDLE;
    bool ui_ready_ = false;

    // stand-ins for missing textures of each kind
    Image dummy_[3];
    VkSampler linear_ = VK_NULL_HANDLE;
    VkSampler point_ = VK_NULL_HANDLE;

    uint64_t presents_ = 0;
    uint32_t guest_w_ = 0, guest_h_ = 0;
    float scale_ = 1;
    uint32_t msaa_ = 1;
    uint32_t msaa_set_ = 0;

    RenderHooks* hooks_ = nullptr;
    HookedConstants hooked_constants_;
    std::vector<std::unique_ptr<Pic>> pictures_;  // MakePicture's
    std::deque<Pic> lent_;                        // until the present
    // what Drawn is about; none once a pass ran
    struct LastDraw {
        const State* state = nullptr;
        const PipelineKey* key = nullptr;
        Variant* vs = nullptr;
        const ShaderOptions* ps_opt = nullptr;
        const TargetBase* bound = nullptr;
        uint32_t count = 0;
    } last_draw_;

    std::unordered_map<uint64_t, Target> targets_;
    ShrunkTargets shrunk_;
    // a shrunk scene is stretched back smoothly
    bool Stretched(const xenos::TextureFetch& t) const {
        if (scale_ >= 1) return false;
        auto r = resolved_.find(ResolvedKey(t.base, 0));
        return r != resolved_.end() && r->second.scale < 1 && r->second.format != DXGI_FORMAT_R32_FLOAT;
    }
    // held until the target is next used
    struct SpanClear {
        uint32_t flags = 0;
        float color[4] = {};
        float z = 0;
        uint8_t stencil = 0;
    };
    std::unordered_map<const Target*, SpanClear> span_clears_;
    std::unordered_map<uint64_t, Texture> textures_;
    std::unordered_map<uint64_t, Texture> pack_textures_;
    struct FetchHash {
        size_t operator()(const std::array<uint32_t, 6>& f) const { return size_t(Hash64(f.data(), sizeof(f))); }
    };
    std::unordered_map<std::array<uint32_t, 6>, Texture*, FetchHash> frame_textures_;
    std::vector<Texture*> hash_ahead_;
    std::function<void(size_t)> hash_job_ = [this](size_t i) { TakeHash(*hash_ahead_[i]); };
    WorkPool pool_;
    std::unordered_map<uint64_t, Resolved> resolved_;
    uint64_t resolves_ = 0;  // so far
    std::unordered_multimap<uint64_t, Resolved> spare_resolved_;
    std::unordered_map<uint32_t, CpuRead> cpu_reads_;
    std::unordered_map<uint32_t, Exports> exports_;
    std::unordered_map<uint64_t, VkPipeline> pipelines_;
    std::vector<Variant*> moduled_;
    std::shared_ptr<PipelineBuilds> builds_ = std::make_shared<PipelineBuilds>();
    std::unordered_set<uint64_t> building_;  // pipelines on the build threads
    std::shared_ptr<PipelinesAhead> ahead_;  // null when the setting is applied
    std::atomic<uint64_t> pipelines_made_ = 0;
    uint64_t pipelines_saved_ = 0;
    std::chrono::steady_clock::time_point cache_saved_ = std::chrono::steady_clock::now();
    std::unordered_map<uint64_t, VkPipeline> pass_pipelines_;
    std::unordered_map<uint64_t, VkShaderModule> pass_modules_;
    std::unordered_map<uint64_t, VkSampler> samplers_;

    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    std::vector<uint64_t> query_value_ = std::vector<uint64_t>(kQueries);
    uint32_t query_next_ = 0;
    struct TitleQuery {
        bool open = false;
        std::vector<uint32_t> draws;
        uint64_t value = 0;
        float per_title = 1;  // host samples for each of the title's
    };
    std::vector<TitleQuery> title_queries_ = std::vector<TitleQuery>(kQuerySlots);
    std::vector<uint32_t> open_queries_;

    struct LastVariant {
        Shader* shader = nullptr;
        ShaderOptions opt;
        Variant* variant = nullptr;
    };

    struct Binds {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkViewport viewport{};
        VkRect2D scissor{};
        float blend_factor[4] = {};
        uint32_t stencil[3] = {};
        uint32_t depth[4] = {};
        uint32_t stencil_ops[2][4] = {};
        uint32_t raster[2] = {};
        float bias[3] = {};
        uint32_t topology[2] = {};
        uint32_t bounded = 0;
        VkBuffer index_buffer = VK_NULL_HANDLE;
        VkDeviceSize index_offset = ~0ull;
        VkDescriptorSet sets[3] = {};
        uint32_t offsets[kDrawBuffers] = {};
        bool valid = false;
    };
    template <class T>
    bool Latch(T& last, const T& now) {
        bool same = L().binds.valid && std::memcmp(&last, &now, sizeof(T)) == 0;
        std::memcpy(&last, &now, sizeof(T));
        return !same;
    }
    struct StageSet {
        VkImageView views[kPsTextures] = {};
        VkSampler samplers[kPsTextures] = {};
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint64_t frame = ~0ull;
    };
    struct Held {
        std::vector<uint8_t> bytes;
        uint32_t offset = 0;
        uint64_t epoch = 0;
    };
    struct LaneFrame {
        VkCommandPool pool = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> buffers;
        size_t used = 0;
        ChunkRing data;
        ChunkRing consts;
        std::vector<VkDescriptorPool> pools;
        size_t pool_at = 0;
        Garbage garbage;
    };
    struct Lane {
        LaneFrame frames[kFrames];
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        size_t at = 0;
        bool rendering = false;
        Image* open[kColorSlots + 1] = {};
        VkImageView open_views[kColorSlots] = {};
        uint32_t open_w = 0;
        uint32_t open_h = 0;
        bool attachments_written = false;
        LastVariant last_variants[2];
        struct FetchOpts {
            const ShaderInfo* info = nullptr;
            uint32_t fetch[32][6];
            bool flat[32];
            bool deep[32];
            int8_t exp_adjust[32];
            uint8_t exp_mask[32];
            uint8_t gamma[32];
        } fetch_opts[2];
        PipelineKey last_key;
        VkPipeline last_pipeline = VK_NULL_HANDLE;
        Binds binds;
        struct TexSlot {
            const TextureBinding* binding = nullptr;
            uint32_t fetch[6] = {};
            uint64_t epoch = 0;
            VkImageView view = VK_NULL_HANDLE;
            VkSampler sampler = VK_NULL_HANDLE;
            ResolveShift resolve;
        } tex_slots[2][kPsTextures];
        StageSet stage_sets[2];
        ResolveShift draw_resolves[2];  // from BindTextures, vertex then pixel
        struct SharedSet {
            const uint8_t* fetch = nullptr;
            const ShaderInfo* info = nullptr;
        } shared_sets[2];
        struct SharedConsts {
            const uint8_t* consts = nullptr;
            uint64_t read[2] = {};
        } shared_consts[2];
        const uint8_t* shared_bools = nullptr;
        const uint8_t* shared_loops = nullptr;
        VkDescriptorSet draw_set = VK_NULL_HANDLE;
        VkBuffer draw_set_buffers[2] = {};
        VkDescriptorSet guest_set = VK_NULL_HANDLE;
        VkBuffer guest_set_consts = VK_NULL_HANDLE;
        StillDraw still;
        VkDescriptorSet still_set = VK_NULL_HANDLE;
        VkBuffer still_set_consts = VK_NULL_HANDLE;
        std::unordered_map<const uint8_t*, DirectStream> direct_streams;
        bool direct = false;
        uint8_t const_last[2][kConstBytes] = {};
        uint32_t const_offset[2] = {};
        bool const_valid[2] = {};
        uint64_t const_held[2][2] = {};
        uint64_t const_epoch[2] = {};
        uint64_t const_epoch_now = 1;
        Held held[kDrawBuffers];
        uint32_t offsets[kDrawBuffers] = {};
        std::vector<uint32_t> index_src;
        std::vector<uint32_t> index_out;
        std::vector<VertexFetchConstant> stream_consts;
        std::vector<std::pair<std::pair<const uint8_t*, uint32_t>, uint32_t>> stream_copies;
        std::vector<KeptVertices> kept_vertices = std::vector<KeptVertices>(kKeptUploads);
        std::vector<KeptIndices> kept_indices = std::vector<KeptIndices>(kKeptUploads);
        uint64_t draw_fences = 0;
        uint64_t upload_epoch = 1;
        VolumeCut cut;
        VkBuffer index_buffer = VK_NULL_HANDLE;
        VkDeviceSize index_offset = 0;
    };
    Lane render_lane_;
    uint64_t tex_epoch_ = 1;
    std::vector<std::unique_ptr<Lane>> lanes_;
    static thread_local Lane* t_lane_;
    Lane& L() { return t_lane_ ? *t_lane_ : render_lane_; }
    LaneFrame* BatchFrame() { return t_lane_ ? &t_lane_->frames[frame_ % kFrames] : nullptr; }
    ChunkRing& DataRing() { return t_lane_ ? BatchFrame()->data : CurrentFrame().data; }
    ChunkRing& ConstRing() { return t_lane_ ? BatchFrame()->consts : CurrentFrame().consts; }

    // batches: draws split over lanes, each its own command buffer
    struct PreparedDraw {
        bool ok = false;
        Bound bound;
        TargetSet targets;
    };
    void Prepare(const State& s, PreparedDraw& p);
    const uint8_t* prepared_fetch_ = nullptr;
    const Shader* prepared_vs_ = nullptr;
    const Shader* prepared_ps_ = nullptr;
    void FetchOptions(const State& s, const ShaderInfo& info, uint32_t side, ShaderOptions& o);
    void PrepareTextures(const State& s, const ShaderInfo& info, uint32_t side, uint32_t slots);
    void RecordLane(Lane& lane, size_t first, size_t end, const DrawFinish& finish);
    bool BatchesDraws() const override { return started_ && !hooks_ && !cap_ && open_queries_.empty(); }
    void DrawBatch(size_t count, const DrawSource& get, const DrawFinish& finish) override;
    std::vector<std::pair<const State*, const DrawArgs*>> batch_;
    std::vector<PreparedDraw> prepared_;
    std::array<uint32_t, 11> prepared_regs_{};
    PreparedDraw prepared_last_;
    bool targets_prepared_ = false;
    struct PreparedSlot {
        const TextureBinding* binding = nullptr;
        uint32_t fetch[6] = {};
    } prepared_slots_[2][kPsTextures];
    std::mutex lane_lock_;
    WorkPool lane_pool_;
    std::mutex exports_lock_;

    std::chrono::steady_clock::time_point fps_start_ = std::chrono::steady_clock::now();
    uint32_t fps_frames_ = 0;
    double fps_ = 0;
};

// another renderer may take the window next
VulkanBackend::~VulkanBackend() {
    if (device_ && device_ready_) {
        vkDeviceWaitIdle(device_);
        if (timeline_owner_) {
            std::unique_lock lock(timeline_owner_->lock);
            timeline_owner_->device = VK_NULL_HANDLE;
        }
        {
            std::unique_lock lock(builds_->lock);
            builds_->alive = false;
        }
        if (ui_ready_) {
            std::lock_guard lock(app::UiLock());
            ImGui_ImplVulkan_Shutdown();
        }
        SavePipelineCache(true);
        pool_.Wait();
        DestroySwapImages();
        if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        for (auto& p : pictures_) {
            DestroyImage(p->own);
            for (Buffer& b : p->texel) DestroyBuffer(b);
        }
        for (auto& [key, t] : targets_) DestroyImage(t.img);
        for (auto& [key, t] : textures_) DestroyImage(t.img);
        for (auto& [key, t] : pack_textures_) DestroyImage(t.img);
        for (auto& [key, r] : resolved_) DestroyImage(r.img);
        for (auto& [key, r] : spare_resolved_) DestroyImage(r.img);
        for (auto& [base, read] : cpu_reads_) {
            for (Buffer& b : read.staging) DestroyBuffer(b);
        }
        for (auto& [base, x] : exports_) DestroyBuffer(x.buffer);
        DestroyBuffer(still_buffer_);
        for (Frame& f : frames_) {
            DestroyGarbage(f.garbage);
            for (ChunkRing* ring : {&f.data, &f.consts, &f.stage}) {
                for (Buffer& b : ring->chunks) DestroyBuffer(b);
            }
            for (VkDescriptorPool p : f.pools) vkDestroyDescriptorPool(device_, p, nullptr);
            vkDestroyCommandPool(device_, f.pool, nullptr);
            vkDestroySemaphore(device_, f.acquired, nullptr);
        }
        for (auto& lane : lanes_) {
            for (LaneFrame& lf : lane->frames) {
                DestroyGarbage(lf.garbage);
                for (ChunkRing* ring : {&lf.data, &lf.consts}) {
                    for (Buffer& b : ring->chunks) DestroyBuffer(b);
                }
                for (VkDescriptorPool p : lf.pools) vkDestroyDescriptorPool(device_, p, nullptr);
                vkDestroyCommandPool(device_, lf.pool, nullptr);
            }
        }
        for (Variant* v : moduled_) {
            vkDestroyShaderModule(device_, v->module, nullptr);
            v->module = VK_NULL_HANDLE;
        }
        for (auto& [key, p] : pipelines_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [key, p] : builds_->done) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [key, p] : pass_pipelines_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [key, m] : pass_modules_) vkDestroyShaderModule(device_, m, nullptr);
        for (auto& [key, s] : samplers_) vkDestroySampler(device_, s, nullptr);
        vkDestroySampler(device_, linear_, nullptr);
        vkDestroySampler(device_, point_, nullptr);
        for (Image& d : dummy_) DestroyImage(d);
        for (Image& o : out_) DestroyImage(o);
        vkDestroySemaphore(device_, timeline_, nullptr);
        vkDestroyQueryPool(device_, query_pool_, nullptr);
        vkDestroyPipelineCache(device_, cache_, nullptr);
        if (guest_buf_) vkDestroyBuffer(device_, guest_buf_, nullptr);
        if (guest_mem_) vkFreeMemory(device_, guest_mem_, nullptr);
        vkDestroyDescriptorPool(device_, ui_pool_, nullptr);
        vkDestroyPipelineLayout(device_, draw_layout_, nullptr);
        vkDestroyPipelineLayout(device_, pass_layout_, nullptr);
        for (VkDescriptorSetLayout l : draw_layouts_) vkDestroyDescriptorSetLayout(device_, l, nullptr);
        vkDestroyDescriptorSetLayout(device_, pass_set_, nullptr);
        memory_.Release();
    }
    if (device_ && vkDestroyDevice) vkDestroyDevice(device_, nullptr);
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

// physical memory as a GPU buffer for in-place streams
void VulkanBackend::OpenGuestMemory() {
    auto fail = [&](const char* why) {
        LOGR("Vulkan: physical memory can't be read in place (%s), vertices are copied", why);
        if (guest_buf_) vkDestroyBuffer(device_, guest_buf_, nullptr);
        if (guest_mem_) vkFreeMemory(device_, guest_mem_, nullptr);
        guest_buf_ = VK_NULL_HANDLE;
        guest_mem_ = VK_NULL_HANDLE;
    };
    if (!host_import_) return fail("no host memory import");
    if (props_.limits.maxStorageBufferRange < mem::kPhysicalSize) return fail("storage range");
    if (!mem::PhysicalMapping()) return fail("no mapping");
    auto get_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(device_, "vkGetMemoryHostPointerPropertiesEXT"));
    if (!get_props) return fail("no vkGetMemoryHostPointerPropertiesEXT");
    void* host = mem::Base() + mem::kPhysical64k;
    constexpr auto kType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (get_props(device_, kType, host, &hp) != VK_SUCCESS || !hp.memoryTypeBits) return fail("pointer refused");
    VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    eb.handleTypes = kType;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb};
    bi.size = mem::kPhysicalSize;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vkCreateBuffer(device_, &bi, nullptr, &guest_buf_) != VK_SUCCESS) {
        guest_buf_ = VK_NULL_HANDLE;
        return fail("buffer");
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, guest_buf_, &req);
    uint32_t bits = req.memoryTypeBits & hp.memoryTypeBits;
    if (!bits) return fail("no memory type");
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = kType;
    imp.pHostPointer = host;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
    ai.allocationSize = mem::kPhysicalSize;
    ai.memoryTypeIndex = uint32_t(std::countr_zero(bits));
    if (vkAllocateMemory(device_, &ai, nullptr, &guest_mem_) != VK_SUCCESS) {
        guest_mem_ = VK_NULL_HANDLE;
        return fail("import");
    }
    if (vkBindBufferMemory(device_, guest_buf_, guest_mem_, 0) != VK_SUCCESS) return fail("bind");
    LOGR("Vulkan: physical memory read in place");
}

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
    if (!LoadVulkan()) {
        LOGE("Vulkan: vulkan-1.dll not found");
        return false;
    }
    if (!CreateInstance() || !PickDevice() || !CreateDevice()) return false;
    memory_.Init(physical_, device_);
    OpenGuestMemory();
    if (!CreateLayouts() || !CreateFrames() || !CreateSwapChain()) return false;
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    LoadPipelineCache();
    LoadRecipes();
    Begin();
    CreateDummies();
    CreateSamplers();
    if (!EnsurePass(Pass::Resolve, VK_FORMAT_R8G8B8A8_UNORM) || !InitUi()) return false;
    scale_ = std::min(app::RenderScale(guest_h_), float(max_size_) / float(std::max(guest_w_, guest_h_)));
    Unbind();
    hooks_ = g_render_hooks.get();
    if (hooks_) {
        hooks_->Settings();
        hooks_->Reset(*this);
    }
    LOGR("Vulkan: %ux%u title, %ux%u window, render scale %.3f", width, height, swap_w_, swap_h_, scale_);
    started_ = true;
    return true;
}

bool VulkanBackend::CreateInstance() {
    instance_ = CreateVulkanInstance();
    if (!instance_) {
        LOGE("Vulkan: no Vulkan 1.3 instance");
        return false;
    }
    VkWin32SurfaceCreateInfoKHR si{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    si.hinstance = GetModuleHandleW(nullptr);
    si.hwnd = static_cast<HWND>(app::Window());
    if (vkCreateWin32SurfaceKHR(instance_, &si, nullptr, &surface_) != VK_SUCCESS) {
        surface_ = VK_NULL_HANDLE;
        LOGE("Vulkan: no surface for the window");
        return false;
    }
    return true;
}

// -1 none
int PresentingFamily(VkPhysicalDevice pd, VkSurfaceKHR surface) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, families.data());
    for (uint32_t i = 0; i < n; i++) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &present);
        if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) return int(i);
    }
    return -1;
}

bool VulkanBackend::PickDevice() {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> devices(n);
    vkEnumeratePhysicalDevices(instance_, &n, devices.data());
    int best = -1;
    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        std::string missing;
        int family = PresentingFamily(pd, surface_);
        bool usable = family >= 0 && VulkanUsable(pd, missing);
        LOGR("Vulkan device: %s, Vulkan %u.%u%s%s", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion),
             VK_API_VERSION_MINOR(p.apiVersion), usable ? "" : ", lacks ", usable ? "" : missing.c_str());
        if (!usable || VulkanDeviceRank(p.deviceType) <= best) continue;
        best = VulkanDeviceRank(p.deviceType);
        physical_ = pd;
        props_ = p;
        family_ = uint32_t(family);
    }
    if (!physical_) {
        LOGE("Vulkan: no device has what the renderer needs");
        return false;
    }
    ubo_align_ = std::max<VkDeviceSize>(props_.limits.minUniformBufferOffsetAlignment, 16);
    ssbo_align_ = std::max<VkDeviceSize>(props_.limits.minStorageBufferOffsetAlignment, 16);
    max_size_ = props_.limits.maxImageDimension2D;
    LOGR("Vulkan adapter: %s, driver %08X", props_.deviceName, props_.driverVersion);
    return true;
}

bool VulkanBackend::CreateDevice() {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, ext.data());
    // YCbCr border blacks need the custom border colour extension
    bool has_border = HasExtension(ext, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    VkPhysicalDeviceCustomBorderColorFeaturesEXT border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceVulkan12Features has12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    if (has_border) has12.pNext = &border;
    // gradients from the triangle's vertices, as on D3D12
    bool has_bary = HasExtension(ext, VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR, has12.pNext};
    if (has_bary) has12.pNext = &bary;
    VkPhysicalDeviceFeatures2 has{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &has12};
    vkGetPhysicalDeviceFeatures2(physical_, &has);
    custom_border_ = has_border && border.customBorderColors && border.customBorderColorWithoutFormat;
    barycentrics_ = kBarycentrics && has_bary && bary.fragmentShaderBarycentric;
    aniso_ = has.features.samplerAnisotropy;
    wireframe_ = has.features.fillModeNonSolid;
    precise_ = has.features.occlusionQueryPrecise;
    depth_bounds_ = has.features.depthBounds;
    robust_ = has.features.robustBufferAccess;
    mirror_once_ = has12.samplerMirrorClampToEdge;

    std::vector<const char*> names = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    if (custom_border_) names.push_back(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    if (barycentrics_) names.push_back(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    if (HasExtension(ext, VK_EXT_HDR_METADATA_EXTENSION_NAME)) names.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME);
    host_import_ = HasExtension(ext, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (host_import_) names.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    VkPhysicalDeviceCustomBorderColorFeaturesEXT want_border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    want_border.customBorderColors = want_border.customBorderColorWithoutFormat = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = f13.synchronization2 = VK_TRUE;
    f13.shaderDemoteToHelperInvocation = VK_TRUE;  // DXC's discard
    if (custom_border_) f13.pNext = &want_border;
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR want_bary{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR, f13.pNext};
    want_bary.fragmentShaderBarycentric = VK_TRUE;
    if (barycentrics_) f13.pNext = &want_bary;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.timelineSemaphore = VK_TRUE;
    f12.samplerMirrorClampToEdge = mirror_once_;
    VkPhysicalDeviceFeatures2 want{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    VkPhysicalDeviceFeatures& f = want.features;
    f.textureCompressionBC = VK_TRUE;
    f.independentBlend = VK_TRUE;
    f.shaderClipDistance = VK_TRUE;
    f.samplerAnisotropy = aniso_;
    f.fillModeNonSolid = wireframe_;
    f.occlusionQueryPrecise = precise_;
    f.depthBounds = depth_bounds_;
    f.robustBufferAccess = robust_;
    f.fragmentStoresAndAtomics = has.features.fragmentStoresAndAtomics;
    f.vertexPipelineStoresAndAtomics = has.features.vertexPipelineStoresAndAtomics;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &want};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.enabledExtensionCount = uint32_t(names.size());
    di.ppEnabledExtensionNames = names.data();
    if (vkCreateDevice(physical_, &di, nullptr, &device_) != VK_SUCCESS) {
        device_ = VK_NULL_HANDLE;
        LOGE("Vulkan: no device");
        return false;
    }
    if (const char* missing = LoadDeviceFunctions(device_)) {
        LOGE("Vulkan: the driver lacks %s", missing);
        return false;
    }
    device_ready_ = true;
    vkGetDeviceQueue(device_, family_, 0, &queue_);
    LOGR("Vulkan features: anisotropy %d, wireframe %d, mirror once %d, border colours %d, precise queries %d, "
         "robust buffers %d, barycentrics %d", aniso_, wireframe_, mirror_once_, custom_border_, precise_, robust_,
         barycentrics_);
    return true;
}

// draws: sets 0 to 3; passes: one pushed set
bool VulkanBackend::CreateLayouts() {
    constexpr VkShaderStageFlags graphics = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    std::vector<VkDescriptorSetLayoutBinding> b;
    for (uint32_t i = 0; i < kDrawBuffers; i++) {
        b.push_back({i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, graphics, nullptr});
    }
    b.push_back({kSpirvVertexBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr});
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    auto make = [&](VkDescriptorSetLayout& out) {
        si.bindingCount = uint32_t(b.size());
        si.pBindings = b.data();
        return vkCreateDescriptorSetLayout(device_, &si, nullptr, &out) == VK_SUCCESS;
    };
    if (!make(draw_layouts_[0])) return false;
    for (uint32_t stage = 0; stage < 2; stage++) {
        uint32_t slots = stage == 0 ? kVsTextures : kPsTextures;
        VkShaderStageFlags flag = stage == 0 ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
        b.clear();
        for (uint32_t i = 0; i < slots; i++) {
            b.push_back({i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, flag, nullptr});
            b.push_back({kSpirvSamplerBinding + i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, flag, nullptr});
        }
        if (!make(draw_layouts_[1 + stage])) return false;
    }
    b.assign(1, {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, graphics, nullptr});
    if (!make(draw_layouts_[3])) return false;
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = uint32_t(std::size(draw_layouts_));
    li.pSetLayouts = draw_layouts_;
    if (vkCreatePipelineLayout(device_, &li, nullptr, &draw_layout_) != VK_SUCCESS) return false;
    b.clear();
    for (uint32_t i = 0; i < kPassBuffers; i++) {
        b.push_back({i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, graphics, nullptr});
    }
    for (uint32_t i = 0; i < kPassViews; i++) {
        b.push_back({kSpirvPassTexture + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, graphics, nullptr});
    }
    for (uint32_t i = 0; i < kPassSamplers; i++) {
        b.push_back({kSpirvPassSampler + i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, graphics, nullptr});
    }
    si.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    if (!make(pass_set_)) return false;
    li.setLayoutCount = 1;
    li.pSetLayouts = &pass_set_;
    return vkCreatePipelineLayout(device_, &li, nullptr, &pass_layout_) == VK_SUCCESS;
}

bool VulkanBackend::CreateFrames() {
    for (Frame& f : frames_) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = family_;
        if (vkCreateCommandPool(device_, &pi, nullptr, &f.pool) != VK_SUCCESS) return false;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vkCreateSemaphore(device_, &si, nullptr, &f.acquired) != VK_SUCCESS) return false;
        f.data.size = kDataChunk;
        f.consts.size = kConstChunk;
        f.stage.size = kStageChunk;
    }
    for (uint32_t i = 1; i < kLanes; i++) {
        auto lane = std::make_unique<Lane>();
        for (LaneFrame& lf : lane->frames) {
            VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pi.queueFamilyIndex = family_;
            if (vkCreateCommandPool(device_, &pi, nullptr, &lf.pool) != VK_SUCCESS) return false;
            lf.data.size = kLaneDataChunk;
            lf.consts.size = kLaneConstChunk;
        }
        lanes_.push_back(std::move(lane));
    }
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    if (vkCreateSemaphore(device_, &si, nullptr, &timeline_) != VK_SUCCESS) return false;
    timeline_owner_ = std::make_shared<Timeline>();
    timeline_owner_->device = device_;
    timeline_owner_->semaphore = timeline_;
    latency_fence_ = std::make_shared<TimelineFence>(timeline_owner_);
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_OCCLUSION;
    qi.queryCount = kQueries;
    if (vkCreateQueryPool(device_, &qi, nullptr, &query_pool_) != VK_SUCCESS) {
        query_pool_ = VK_NULL_HANDLE;
        LOGE("Vulkan: no occlusion queries, the title's stay pending");
    }
    return true;
}

// FIFO waits for vblank
VkPresentModeKHR VulkanBackend::PresentMode(bool vsync) const {
    if (vsync) return VK_PRESENT_MODE_FIFO_KHR;
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, modes.data());
    for (VkPresentModeKHR m : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR}) {
        if (std::find(modes.begin(), modes.end(), m) != modes.end()) return m;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

void VulkanBackend::DestroySwapImages() {
    for (Image& i : swap_images_) {
        if (i.attach) vkDestroyImageView(device_, i.attach, nullptr);
    }
    swap_images_.clear();
    for (VkSemaphore s : rendered_) vkDestroySemaphore(device_, s, nullptr);
    rendered_.clear();
}

// minimized windows get one once restored
bool VulkanBackend::CreateSwapChain() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps);
    uint32_t w = uint32_t(std::max<LONG>(rc.right - rc.left, 1));
    uint32_t h = uint32_t(std::max<LONG>(rc.bottom - rc.top, 1));
    if (caps.currentExtent.width != UINT32_MAX) {
        w = caps.currentExtent.width;
        h = caps.currentExtent.height;
    }
    if (!w || !h) return true;
    vsync_ = app::Get().vsync;
    PickSwapFormat();
    VkSwapchainKHR old = swapchain_;
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = std::max<uint32_t>(caps.minImageCount, kFrames);
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = swap_format_;
    ci.imageColorSpace = swap_space_;
    ci.imageExtent = {w, h};
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageUsage |= caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    swap_copies_ = caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = PresentMode(vsync_);
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = old;
    constexpr int kTries = 40;
    VkResult r = VK_ERROR_NATIVE_WINDOW_IN_USE_KHR;
    for (int i = 0; i < kTries && r == VK_ERROR_NATIVE_WINDOW_IN_USE_KHR; i++) {
        if (i) Sleep(25);
        r = vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_);
    }
    if (r != VK_SUCCESS) {
        swapchain_ = old;
        LOGE("Vulkan: no swap chain (%d)", int(r));
        return false;
    }
    DestroySwapImages();
    if (old) vkDestroySwapchainKHR(device_, old, nullptr);
    uint32_t count = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, nullptr);
    std::vector<VkImage> images(count);
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, images.data());
    for (VkImage image : images) {
        Image i;
        i.image = image;
        i.format = swap_format_;
        i.w = w;
        i.h = h;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = swap_format_;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device_, &vi, nullptr, &i.attach);
        swap_images_.push_back(i);
        VkSemaphore s = VK_NULL_HANDLE;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device_, &si, nullptr, &s);
        rendered_.push_back(s);
    }
    swap_w_ = w;
    swap_h_ = h;
    swap_stale_ = false;
    return true;
}

void VulkanBackend::CreateDummies() {
    ImageDesc d2{VK_FORMAT_R8G8B8A8_UNORM, 1, 1, kTextureUsage};
    ImageDesc d3 = d2;
    d3.depth = 2;
    ImageDesc cube = d2;
    cube.layers = 6;
    cube.cube = true;
    CreateImage(d2, dummy_[0]);
    CreateImage(d3, dummy_[1]);
    CreateImage(cube, dummy_[2]);
    VkClearColorValue zero{};
    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    for (Image& img : dummy_) {
        if (!img.image) continue;
        UploadTransition(img, kCopyDest);
        vkCmdClearColorImage(UploadCmd(), img.image, kCopyDest, &zero, 1, &all);
        UploadTransition(img, kReadOnly);
    }
}

void VulkanBackend::CreateSamplers() {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = VK_LOD_CLAMP_NONE;
    vkCreateSampler(device_, &si, nullptr, &linear_);
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    vkCreateSampler(device_, &si, nullptr, &point_);
}

// Vulkan 1.3 drops the KHR suffix ImGui asks for
PFN_vkVoidFunction VulkanBackend::UiFunction(const char* name, void* self) {
    auto* b = static_cast<VulkanBackend*>(self);
    PFN_vkVoidFunction f = vkGetDeviceProcAddr(b->device_, name);
    if (!f) f = vkGetInstanceProcAddr(b->instance_, name);
    std::string_view n(name);
    if (!f && n.ends_with("KHR")) f = vkGetDeviceProcAddr(b->device_, std::string(n.substr(0, n.size() - 3)).c_str());
    return f;
}

bool VulkanBackend::InitUi() {
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pi.maxSets = 8;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(device_, &pi, nullptr, &ui_pool_) != VK_SUCCESS) return false;
    ImGui_ImplVulkan_InitInfo ii{};
    ii.Instance = instance_;
    ii.PhysicalDevice = physical_;
    ii.Device = device_;
    ii.QueueFamily = family_;
    ii.Queue = queue_;
    ii.DescriptorPool = ui_pool_;
    ii.MinImageCount = 2;
    ii.ImageCount = kFrames;
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.UseDynamicRendering = true;
    ii.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &kSwapFormat;
    std::lock_guard lock(app::UiLock());
    if (!ImGui_ImplVulkan_LoadFunctions(UiFunction, this) || !ImGui_ImplVulkan_Init(&ii)) {
        LOGE("Vulkan: the overlay could not be set up");
        return false;
    }
    ui_ready_ = true;
    return true;
}

// cache\pipelines_vulkan.bin: the driver header names device and driver
void VulkanBackend::LoadPipelineCache() {
    std::vector<char> data;
    std::filesystem::path path = app::ExeDir() / "cache" / "pipelines_vulkan.bin";
    if (std::ifstream in{path, std::ios::binary}) data.assign(std::istreambuf_iterator<char>(in), {});
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = data.size();
    ci.pInitialData = data.empty() ? nullptr : data.data();
    if (vkCreatePipelineCache(device_, &ci, nullptr, &cache_) == VK_SUCCESS) {
        LOGR("pipeline cache pipelines_vulkan.bin: %.1f MB", data.size() / 1048576.0);
        return;
    }
    ci.initialDataSize = 0;
    ci.pInitialData = nullptr;
    if (vkCreatePipelineCache(device_, &ci, nullptr, &cache_) != VK_SUCCESS) cache_ = VK_NULL_HANDLE;
}

// earlier runs' pipelines made before the first frame
void VulkanBackend::LoadRecipes() {
    auto start = std::chrono::steady_clock::now();
    auto run = [this](size_t n, const std::function<void(size_t)>& job) { pool_.Run(n, job); };
    Recipes::Set set = Recipes::Shared().Build(ShaderTarget::Spirv, run);
    const std::vector<Recipes::Built>& built = set.built;
    PrecompileSources(ShaderTarget::Spirv);
    std::vector<VkShaderModule> modules(built.size(), VK_NULL_HANDLE);
    std::vector<uint64_t> keys(built.size());
    for (size_t i = 0; i < built.size(); i++) {
        const auto& code = built[i].code;
        if (code.empty()) continue;
        modules[i] = Module(code.data(), code.size());
        keys[i] = Hash64(code.data(), code.size());
    }
    size_t made = 0;
    pool_.Run(set.recipes.size(), [&](size_t i) {
        if (!set.Whole(i)) return;
        PipelineKey k = KeyOf(set.recipes[i].state, msaa_);
        auto [vs, ps] = set.uses[i];
        VkShaderModule pm = ps == SIZE_MAX ? VK_NULL_HANDLE : modules[ps];
        if (!modules[vs] || (ps != SIZE_MAX && !pm)) return;
        k.vs = keys[vs];
        k.ps = ps == SIZE_MAX ? 0 : keys[ps];
        uint64_t key = Hash64(&k, sizeof(k));
        {
            std::lock_guard lock(lane_lock_);
            if (!pipelines_.try_emplace(key, VK_NULL_HANDLE).second) return;
        }
        VkPipeline p = MakePipeline(k, modules[vs], pm);
        std::lock_guard lock(lane_lock_);
        pipelines_[key] = p;
        made += p != VK_NULL_HANDLE;
    });
    for (VkShaderModule m : modules) vkDestroyShaderModule(device_, m, nullptr);
    // a refused one is tried again by its draw
    std::erase_if(pipelines_, [](const auto& e) { return !e.second; });
    if (set.compiled || made) SavePipelineCache(true);
    auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    LOGR("Vulkan: %zu recipes, %zu variants (%zu compiled), %zu pipelines made from them in %lld ms",
         set.recipes.size(), built.size(), set.compiled, made, static_cast<long long>(took.count()));
}

// on the build threads, the old setting stays on screen meanwhile
void VulkanBackend::PrepareAhead(uint32_t msaa_set) {
    if (ahead_) ahead_->cancel = true;
    ahead_ = std::make_shared<PipelinesAhead>();
    ahead_->msaa_set = msaa_set;
    ahead_->msaa = Samples(msaa_set);
    auto make = [this, builds = builds_, a = ahead_](size_t i) {
        std::shared_lock lock(builds->lock);
        if (a->cancel || !builds->alive) return;
        const PipelinesAhead::Making& m = a->making[i];
        VkShaderModule vs = Module(m.vs->data(), m.vs->size());
        VkShaderModule ps = m.ps ? Module(m.ps->data(), m.ps->size()) : VK_NULL_HANDLE;
        VkPipeline p = vs && (ps || !m.ps) ? MakePipeline(m.key, vs, ps) : VK_NULL_HANDLE;
        vkDestroyShaderModule(device_, vs, nullptr);
        vkDestroyShaderModule(device_, ps, nullptr);
        if (p) {
            std::lock_guard done(builds->done_lock);
            builds->done.emplace_back(Hash64(&m.key, sizeof(m.key)), p);
            builds->ready.store(true, std::memory_order_release);
        }
        if (--a->left == 0) a->done = true;
    };
    Post([this, builds = builds_, a = ahead_, make] {
        if (a->cancel) return;
        a->set = Recipes::Shared().Build(ShaderTarget::Spirv, [](size_t n, const std::function<void(size_t)>& job) {
            for (size_t i = 0; i < n; i++) job(i);
        });
        std::shared_lock lock(builds->lock);
        if (a->cancel || !builds->alive) return;
        std::unordered_set<uint64_t> seen;
        for (size_t i = 0; i < a->set.recipes.size(); i++) {
            if (!a->set.Whole(i)) continue;
            const std::vector<uint8_t>& vs = a->set.Vs(i);
            const std::vector<uint8_t>* ps = a->set.Ps(i);
            PipelineKey k = KeyOf(a->set.recipes[i].state, a->msaa);
            k.vs = Hash64(vs.data(), vs.size());
            k.ps = ps ? Hash64(ps->data(), ps->size()) : 0;
            if (seen.insert(Hash64(&k, sizeof(k))).second) a->making.push_back({k, &vs, ps});
        }
        {
            std::lock_guard shared(lane_lock_);
            std::erase_if(a->making, [&](const auto& m) { return pipelines_.contains(Hash64(&m.key, sizeof(m.key))); });
        }
        a->left = a->making.size();
        if (a->making.empty()) a->done = true;
        for (size_t i = 0; i < a->making.size(); i++) Post([make, i] { make(i); }, true);
    }, true);
}

// written via a temp file, so a crash keeps the last one
void VulkanBackend::SavePipelineCache(bool wait) {
    size_t size = 0;
    if (!cache_ || vkGetPipelineCacheData(device_, cache_, &size, nullptr) != VK_SUCCESS || !size) return;
    auto data = std::make_shared<std::vector<char>>(size);
    if (vkGetPipelineCacheData(device_, cache_, &size, data->data()) != VK_SUCCESS) return;
    pipelines_saved_ = pipelines_made_;
    cache_saved_ = std::chrono::steady_clock::now();
    auto write = [data, size] {
        static std::mutex writing;
        std::lock_guard lock(writing);
        std::filesystem::path dir = app::ExeDir() / "cache";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        std::filesystem::path tmp = dir / "pipelines_vulkan.tmp";
        {
            std::ofstream out{tmp, std::ios::binary};
            out.write(data->data(), std::streamsize(size));
            if (!out) return;
        }
        std::filesystem::rename(tmp, dir / "pipelines_vulkan.bin", ec);
    };
    if (wait) {
        write();
    } else {
        Post(write);
    }
}


bool VulkanBackend::CreateImage(const ImageDesc& d, Image& out) {
    out = {};
    bool depth = d.format == kDepthFormat;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = d.cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    if (d.mutable_format) ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    ci.imageType = d.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ci.format = d.format;
    ci.extent = {std::max(d.w, 1u), std::max(d.h, 1u), std::max(d.depth, 1u)};
    ci.mipLevels = d.levels;
    ci.arrayLayers = d.layers;
    ci.samples = SampleBits(d.samples);
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = d.usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ci, nullptr, &out.image) != VK_SUCCESS) {
        out.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, out.image, &req);
    bool bound = memory_.Allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, out.mem) &&
                 vkBindImageMemory(device_, out.image, out.mem.memory, out.mem.offset) == VK_SUCCESS;
    out.format = d.format;
    out.aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    out.w = ci.extent.width;
    out.h = ci.extent.height;
    out.depth = ci.extent.depth;
    out.levels = d.levels;
    out.layer_count = d.layers;
    out.samples = d.samples;
    out.view_type = d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
    if (d.cube && d.layers == 6) out.view_type = VK_IMAGE_VIEW_TYPE_CUBE;
    else if (d.layers > 1) out.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = out.image;
    vi.viewType = out.view_type;
    vi.format = d.format;
    VkImageAspectFlags read = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange = {read, 0, d.levels, 0, d.layers};
    bool viewed = bound && vkCreateImageView(device_, &vi, nullptr, &out.view) == VK_SUCCESS;
    bool attachment = d.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    if (viewed && attachment) {
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.subresourceRange = {out.aspect, 0, 1, 0, 1};
        viewed = vkCreateImageView(device_, &vi, nullptr, &out.attach) == VK_SUCCESS;
        for (uint32_t layer = 1; viewed && layer < d.layers; layer++) {
            if (out.layers.empty()) out.layers.push_back(out.attach);
            VkImageView v = VK_NULL_HANDLE;
            vi.subresourceRange.baseArrayLayer = layer;
            viewed = vkCreateImageView(device_, &vi, nullptr, &v) == VK_SUCCESS;
            out.layers.push_back(v);
        }
    }
    if (!viewed) {
        DestroyImage(out);
        return false;
    }
    return true;
}

void VulkanBackend::DestroyImage(Image& i) {
    for (auto& [key, v] : i.swizzled) vkDestroyImageView(device_, v, nullptr);
    for (size_t l = 1; l < i.layers.size(); l++) vkDestroyImageView(device_, i.layers[l], nullptr);
    if (i.view) vkDestroyImageView(device_, i.view, nullptr);
    if (i.attach) vkDestroyImageView(device_, i.attach, nullptr);
    if (i.image) vkDestroyImage(device_, i.image, nullptr);
    memory_.Free(i.mem);
    i = {};
}

VkImageView VulkanBackend::View(Image& img, VkImageViewType type, uint32_t swizzle, VkFormat format) {
    if (format == VK_FORMAT_UNDEFINED) format = img.format;
    if (type == img.view_type && swizzle == kIdentitySwizzle && format == img.format) return img.view;
    uint64_t key = uint64_t(type) | uint64_t(swizzle) << 8 | uint64_t(format) << 24;
    if (t_lane_) {
        auto found = img.swizzled.find(key);
        return found == img.swizzled.end() ? VK_NULL_HANDLE : found->second;
    }
    auto [it, added] = img.swizzled.try_emplace(key, VK_NULL_HANDLE);
    if (!added) return it->second;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = type;
    vi.format = format;
    vi.components = Mapping(swizzle);
    bool depth = img.aspect & VK_IMAGE_ASPECT_DEPTH_BIT;
    uint32_t layers = type == VK_IMAGE_VIEW_TYPE_2D || type == VK_IMAGE_VIEW_TYPE_3D ? 1 : img.layer_count;
    VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange = {aspect, 0, img.levels, 0, layers};
    if (vkCreateImageView(device_, &vi, nullptr, &it->second) != VK_SUCCESS) it->second = VK_NULL_HANDLE;
    return it->second;
}

// one level and layer as an attachment
VkImageView VulkanBackend::AttachView(Image& img, uint32_t level, uint32_t layer) {
    if (level == 0) return img.layers.empty() ? img.attach : img.layers[layer];
    uint64_t key = 1ull << 63 | uint64_t(level) << 32 | layer;  // past every View key
    auto [it, added] = img.swizzled.try_emplace(key, VK_NULL_HANDLE);
    if (!added) return it->second;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = img.format;
    vi.subresourceRange = {img.aspect, level, 1, layer, 1};
    if (vkCreateImageView(device_, &vi, nullptr, &it->second) != VK_SUCCESS) it->second = VK_NULL_HANDLE;
    return it->second;
}

// a depth image's stencil in green, as Direct3D reads it
VkImageView VulkanBackend::StencilView(Image& img) {
    auto [it, added] = img.swizzled.try_emplace(1ull << 62, VK_NULL_HANDLE);  // past every View key
    if (!added) return it->second;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = img.format;
    vi.components.g = VK_COMPONENT_SWIZZLE_R;
    vi.subresourceRange = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device_, &vi, nullptr, &it->second) != VK_SUCCESS) it->second = VK_NULL_HANDLE;
    return it->second;
}

// readback memory prefers CPU cached
bool VulkanBackend::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want,
                                 Buffer& out) {
    out = {};
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<VkDeviceSize>(size, 4);
    bi.usage = usage;
    if (vkCreateBuffer(device_, &bi, nullptr, &out.buffer) != VK_SUCCESS) {
        out.buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    std::unique_lock lock(lane_lock_, std::defer_lock);
    if (t_lane_) lock.lock();
    bool allocated = memory_.Allocate(req, want, true, out.mem) ||
                     ((want & cached) && memory_.Allocate(req, want & ~cached, true, out.mem));
    if (!allocated || vkBindBufferMemory(device_, out.buffer, out.mem.memory, out.mem.offset) != VK_SUCCESS) {
        DestroyBuffer(out);
        return false;
    }
    out.size = bi.size;
    return true;
}

void VulkanBackend::DestroyBuffer(Buffer& b) {
    if (b.buffer) vkDestroyBuffer(device_, b.buffer, nullptr);
    memory_.Free(b.mem);
    b = {};
}

// freed once the GPU is past the frame
void VulkanBackend::Retire(Image& i) {
    for (Image* open : L().open) {
        if (open == &i) EndRendering();
    }
    if (i.image) CurrentFrame().garbage.images.push_back(std::move(i));
    i = {};
}

void VulkanBackend::Retire(Buffer& b) {
    if (b.buffer) CurrentFrame().garbage.buffers.push_back(b);
    b = {};
}

void VulkanBackend::DestroyGarbage(Garbage& g) {
    for (Image& i : g.images) DestroyImage(i);
    for (Buffer& b : g.buffers) DestroyBuffer(b);
    for (VkImageView v : g.views) vkDestroyImageView(device_, v, nullptr);
    g = {};
}

Alloc VulkanBackend::Take(ChunkRing& ring, VkDeviceSize size, VkDeviceSize align, VkDeviceSize reach) {
    Frame& f = CurrentFrame();
    reach = std::max(reach, size);
    g_perf.upload_bytes += size;
    if (reach > ring.size) {
        Buffer b;
        if (!CreateBuffer(reach, kChunkUsage, kHostWrite, b)) return {};
        (t_lane_ ? BatchFrame()->garbage : f.garbage).buffers.push_back(b);
        return {b.buffer, 0, b.mem.map};
    }
    VkDeviceSize at = (ring.used + align - 1) & ~(align - 1);
    if (ring.chunks.empty() || at + reach > ring.size) {
        if (!ring.chunks.empty()) ring.at++;
        if (ring.at >= ring.chunks.size()) {
            Buffer b;
            if (!CreateBuffer(ring.size, kChunkUsage, kHostWrite, b)) return {};
            ring.chunks.push_back(b);
            ring.at = ring.chunks.size() - 1;
        }
        at = 0;
        if (&ring == &DataRing()) L().upload_epoch++;
        if (&ring == &ConstRing()) L().const_epoch_now++;
        L().draw_set = VK_NULL_HANDLE;
    }
    ring.used = at + size;
    Buffer& b = ring.chunks[ring.at];
    return {b.buffer, at, b.mem.map + at};
}

void VulkanBackend::ReserveData(VkDeviceSize size) {
    ChunkRing& ring = DataRing();
    if (!ring.chunks.empty() && ring.used + size <= ring.size) return;
    Take(ring, 0, 1, size);
}


void VulkanBackend::Begin() {
    Frame& f = CurrentFrame();
    f.upload = NextBuffer(f.pool, f.buffers, f.used);
    f.cmd = NextBuffer(f.pool, f.buffers, f.used);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(f.upload, &bi);
    vkBeginCommandBuffer(f.cmd, &bi);
    Unbind();
}

VkCommandBuffer VulkanBackend::NextBuffer(VkCommandPool pool, std::vector<VkCommandBuffer>& buffers, size_t& used) {
    if (used == buffers.size()) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(device_, &ai, &cb);
        buffers.push_back(cb);
    }
    return buffers[used++];
}

void VulkanBackend::Submit(bool wait, const Presenting* p) {
    EndRendering();
    Frame& f = CurrentFrame();
    if (std::exchange(still_stored_, false)) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(f.upload, &di);
    }
    vkEndCommandBuffer(f.upload);
    vkEndCommandBuffer(f.cmd);
    std::vector<VkCommandBufferSubmitInfo> cbs;
    cbs.reserve(f.chain.size() + 2);
    cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.upload, 0});
    for (VkCommandBuffer cb : f.chain) cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0});
    cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.cmd, 0});
    f.chain.clear();
    VkSemaphoreSubmitInfo signals[2] = {};
    signals[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_, ++value_,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSemaphoreSubmitInfo acquired{};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = uint32_t(cbs.size());
    si.pCommandBufferInfos = cbs.data();
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = signals;
    if (p) {
        acquired = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p->acquired, 0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};
        signals[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p->rendered, 0,
                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &acquired;
        si.signalSemaphoreInfoCount = 2;
    }
    latency::Executed();
    VkResult r = vkQueueSubmit2(queue_, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS && !lost_.exchange(true)) LOGE("Vulkan: submit failed (%d), the GPU is lost", int(r));
    f.value = value_;
    for (uint32_t q : open_queries_) title_queries_[q].value = value_;
    if (wait) WaitValue(value_);
}

void VulkanBackend::RecycleFrame(Frame& f) {
    WaitValue(f.value);
    vkResetCommandPool(device_, f.pool, 0);
    f.used = 0;
    DestroyGarbage(f.garbage);
    for (ChunkRing* ring : {&f.data, &f.consts, &f.stage}) {
        ring->at = 0;
        ring->used = 0;
    }
    for (VkDescriptorPool p : f.pools) vkResetDescriptorPool(device_, p, 0);
    f.pool_at = 0;
    render_lane_.draw_set = VK_NULL_HANDLE;
    render_lane_.guest_set = VK_NULL_HANDLE;
    render_lane_.still_set = VK_NULL_HANDLE;
    render_lane_.upload_epoch++;
    render_lane_.const_epoch_now++;
    size_t at = &f - frames_;
    for (auto& lane : lanes_) {
        LaneFrame& lf = lane->frames[at];
        vkResetCommandPool(device_, lf.pool, 0);
        lf.used = 0;
        DestroyGarbage(lf.garbage);
        for (ChunkRing* ring : {&lf.data, &lf.consts}) {
            ring->at = 0;
            ring->used = 0;
        }
        for (VkDescriptorPool p : lf.pools) vkResetDescriptorPool(device_, p, 0);
        lf.pool_at = 0;
        lane->draw_set = VK_NULL_HANDLE;
        lane->guest_set = VK_NULL_HANDLE;
        lane->still_set = VK_NULL_HANDLE;
        lane->upload_epoch++;
        lane->const_epoch_now++;
    }
}

uint64_t VulkanBackend::Completed() {
    uint64_t v = 0;
    vkGetSemaphoreCounterValue(device_, timeline_, &v);
    return v;
}

// after a lost GPU nothing finishes
void VulkanBackend::WaitValue(uint64_t v) {
    if (lost_ || v <= Completed()) return;
    app::CostTimer timer(app::g_cost.gpu_wait_ns);
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &v;
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_ERROR_DEVICE_LOST && !lost_.exchange(true)) {
        LOGE("Vulkan: the GPU is lost");
    }
}

// barriers end the open render pass
void VulkanBackend::Transition(Image& img, VkImageLayout to) {
    if (img.layout == to || !img.image) return;
    if (t_lane_) {
        static std::atomic<bool> logged = false;
        if (!logged.exchange(true)) LOGE("Vulkan: a batch draw found an image not prepared for it");
        return;
    }
    EndRendering();
    bool depth = img.aspect & VK_IMAGE_ASPECT_DEPTH_BIT;
    Use src = UseOf(img.layout, depth);
    Use dst = UseOf(to, depth);
    if (to == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) dst = {VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src.stage;
    b.srcAccessMask = src.access;
    b.dstStageMask = dst.stage;
    b.dstAccessMask = dst.access;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(Cmd(), &di);
    img.layout = to;
}

void VulkanBackend::UploadTransition(Image& img, VkImageLayout to) {
    Use src = UseOf(img.layout, false);
    Use dst = UseOf(to, false);
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src.stage;
    b.srcAccessMask = src.access;
    b.dstStageMask = dst.stage;
    b.dstAccessMask = dst.access;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(UploadCmd(), &di);
    img.layout = to;
}

void VulkanBackend::BeginRendering(Image* const colors[kColorSlots], const VkImageView views[kColorSlots],
                                   Image* depth, uint32_t level) {
    bool same = L().rendering && L().open[kColorSlots] == depth;
    for (uint32_t i = 0; i < kColorSlots && same; i++) same = L().open[i] == colors[i] && L().open_views[i] == views[i];
    if (same) return;
    EndRendering();
    for (uint32_t i = 0; i < kColorSlots; i++) {
        if (colors[i]) Transition(*colors[i], kAttachment);
    }
    if (depth) Transition(*depth, kAttachment);
    if (L().attachments_written) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstAccessMask = mb.srcAccessMask | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(Cmd(), &di);
        L().attachments_written = false;
    }
    VkRenderingAttachmentInfo ca[kColorSlots] = {};
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    uint32_t count = 0;
    uint32_t w = UINT32_MAX;
    uint32_t h = UINT32_MAX;
    for (uint32_t i = 0; i < kColorSlots; i++) {
        ca[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca[i].imageLayout = kAttachment;
        ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (!colors[i]) continue;
        ca[i].imageView = views[i];
        count = i + 1;
        w = std::min(w, std::max(colors[i]->w >> level, 1u));
        h = std::min(h, std::max(colors[i]->h >> level, 1u));
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    if (depth) {
        da.imageView = depth->attach;
        da.imageLayout = kAttachment;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &da;
        w = std::min(w, depth->w);
        h = std::min(h, depth->h);
    }
    ri.renderArea = {{0, 0}, {w, h}};
    L().open_w = w;
    L().open_h = h;
    ri.layerCount = 1;
    ri.colorAttachmentCount = count;
    ri.pColorAttachments = ca;
    vkCmdBeginRendering(Cmd(), &ri);
    L().rendering = true;
    std::copy(colors, colors + kColorSlots, L().open);
    std::copy(views, views + kColorSlots, L().open_views);
    L().open[kColorSlots] = depth;
}

// one colour attachment alone, as the passes draw; view of level
void VulkanBackend::BeginRendering(Image& color, VkImageView view, uint32_t level) {
    Image* colors[kColorSlots] = {&color};
    VkImageView views[kColorSlots] = {view};
    BeginRendering(colors, views, nullptr, level);
}

void VulkanBackend::EndRendering() {
    if (!L().rendering) return;
    vkCmdEndRendering(Cmd());
    L().rendering = false;
    std::fill(std::begin(L().open), std::end(L().open), nullptr);
    std::fill(std::begin(L().open_views), std::end(L().open_views), VK_NULL_HANDLE);
    L().attachments_written = true;
}

void VulkanBackend::HostBarrier() {
    EndRendering();
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | kShaderStages;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(Cmd(), &di);
}

// y flipped: Vulkan clip space points down
void VulkanBackend::SetViewport(float x, float y, float w, float h) {
    VkViewport vp{x, y + h, w, -h, 0, 1};
    vkCmdSetViewport(Cmd(), 0, 1, &vp);
}

VkDescriptorSet VulkanBackend::NewSet(VkDescriptorSetLayout layout) {
    Frame& f = CurrentFrame();
    std::vector<VkDescriptorPool>& pools = t_lane_ ? BatchFrame()->pools : f.pools;
    size_t& pool_at = t_lane_ ? BatchFrame()->pool_at : f.pool_at;
    g_perf.sets++;
    for (;; pool_at++) {
        if (pool_at == pools.size()) {
            VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kSetsPerPool},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool},
                                            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSetsPerPool * kPsTextures},
                                            {VK_DESCRIPTOR_TYPE_SAMPLER, kSetsPerPool * kPsTextures}};
            VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pi.maxSets = kSetsPerPool;
            pi.poolSizeCount = uint32_t(std::size(sizes));
            pi.pPoolSizes = sizes;
            VkDescriptorPool p = VK_NULL_HANDLE;
            if (vkCreateDescriptorPool(device_, &pi, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
            pools.push_back(p);
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pools[pool_at];
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device_, &ai, &set) == VK_SUCCESS) return set;
    }
}


Target* VulkanBackend::EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height, bool title) {
    if (width == 0) return nullptr;
    uint64_t key = 0;
    if (hooks_ && !hooks_->TargetKey(sf, depth, key)) return nullptr;
    uint64_t map_key = TargetMapKey(sf.base, sf.format, sf.samples, depth, width, title ? ~key : key);
    Target& t = targets_[map_key];
    t.used = presents_;
    float want = title ? 1.0f : depth ? scale_ : shrunk_.Scale(map_key, scale_);
    float scale = EdgeScale(want, width, std::max(height, t.height));
    if (t.img.image && t.height >= height && t.scale == scale) return &t;
    Target old = std::move(t);
    t = {};
    t.used = presents_;
    t.depth = depth;
    t.surface = sf;
    t.samples = HostSamples(sf.samples);
    t.key = key;
    t.tag = old.tag;
    t.width = width;
    t.height = std::max(height, old.height);
    t.scale = scale;
    t.fmt = depth ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : ColorFormat(sf.format);
    if (hooks_) hooks_->MakeTarget(sf, depth, t.width, t.height, t.scale, t.samples, t.fmt);
    t.scale = EdgeScale(t.scale, t.width, t.height);
    t.w = uint32_t(std::ceil(t.width * t.scale));
    t.h = uint32_t(std::ceil(t.height * t.scale));
    if (!MakeTargetImage(t)) {
        LOGE("Vulkan: target %ux%u format %u failed", t.w, t.h, sf.format);
        if (old.img.image) Retire(old.img);
        span_clears_.erase(&t);
        targets_.erase(map_key);
        return nullptr;
    }
    // a grown target keeps what was drawn
    if (old.img.image && t.samples == 1 && old.fmt == t.fmt && old.scale == t.scale) {
        Transition(old.img, kCopySource);
        Transition(t.img, kCopyDest);
        VkImageCopy region{};
        region.srcSubresource = {depth ? old.img.aspect : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 0, 0, 1};
        region.dstSubresource = region.srcSubresource;
        region.extent = {old.w, old.h, 1};
        vkCmdCopyImage(Cmd(), old.img.image, kCopySource, t.img.image, kCopyDest, 1, &region);
    }
    if (old.img.image) Retire(old.img);
    ReleasePicture(old.copy);
    ReleasePicture(old.stencil);
    if (cap_rt_ == &t) cap_rt_ = nullptr;
    return &t;
}

// cleared as a new D3D target starts
bool VulkanBackend::MakeTargetImage(Target& t) {
    ImageDesc d;
    d.w = std::max(t.w, 1u);
    d.h = std::max(t.h, 1u);
    d.samples = t.samples;
    if (t.depth) {
        d.format = kDepthFormat;
        d.usage = kTargetUsage | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        t.attach_format = kDepthFormat;
    } else {
        bool console = t.fmt == ColorFormat(t.surface.format);  // left so by the hooks
        d.format = Vk(console ? ColorResourceFormat(t.surface.format) : t.fmt);
        d.usage = kTargetUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        d.mutable_format = console && t.surface.format <= 1;
        t.attach_format = Vk(t.fmt);
    }
    if (!CreateImage(d, t.img)) return false;
    t.read = d.format;
    t.read_view = t.img.view;
    Transition(t.img, kCopyDest);
    VkImageSubresourceRange all{t.img.aspect, 0, 1, 0, 1};
    if (t.depth) {
        VkClearDepthStencilValue far_plane{0, 0};
        vkCmdClearDepthStencilImage(Cmd(), t.img.image, kCopyDest, &far_plane, 1, &all);
    } else {
        VkClearColorValue black{};
        vkCmdClearColorImage(Cmd(), t.img.image, kCopyDest, &black, 1, &all);
    }
    return true;
}

// sRGB format of its pair when that's its own
VkImageView VulkanBackend::TargetView(Target& t) {
    if (t.depth || t.attach_format == t.img.format) return t.img.attach;
    return View(t.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle, t.attach_format);
}

// fewer until every format supports them; 0 is 1
uint32_t VulkanBackend::Samples(uint32_t want) {
    static constexpr VkFormat kFormats[] = {
        VK_FORMAT_R8G8B8A8_UNORM,        VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16B16A16_SFLOAT,   VK_FORMAT_R32_SFLOAT,               VK_FORMAT_R32G32_SFLOAT,
        kDepthFormat,
    };
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](VkFormat f) {
        VkImageUsageFlags usage = kTargetUsage | (f == kDepthFormat ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                                     : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        VkImageFormatProperties p{};
        VkResult r = vkGetPhysicalDeviceImageFormatProperties(physical_, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                              usage, 0, &p);
        return r == VK_SUCCESS && (p.sampleCounts & n);
    };
    while (n > 1 && !std::all_of(std::begin(kFormats), std::end(kFormats), has)) n /= 2;
    LOGR("Vulkan: MSAA %ux (asked %u)", n, want);
    return n;
}

void VulkanBackend::DropTargets() {
    EndRendering();
    for (auto& [key, t] : targets_) Retire(t.img);
    targets_.clear();
    span_clears_.clear();
    cap_rt_ = nullptr;
    Unbind();
}

Target* VulkanBackend::ColorTarget(const State& s, uint32_t i, uint32_t height, bool tested) {
    Edram sf = ColorSurface(s, i);
    uint32_t width = TargetWidth(s);
    // a float target saved through its integer form is the same one
    if (sf.format == kColor2_10_10_10) {
        Edram held = sf;
        held.format = kColor2_10_10_10Float;
        uint64_t key = 0;
        bool keyed = !hooks_ || hooks_->TargetKey(held, false, key);
        auto made = targets_.find(TargetMapKey(held.base, held.format, held.samples, false, width, key));
        if (keyed && made != targets_.end() && made->second.img.image) sf = held;
    }
    if (tested && scale_ < 1) shrunk_.Tested(TargetMapKey(sf.base, sf.format, sf.samples, false, width, 0));
    return EnsureTarget(sf, false, width, height);
}

Target* VulkanBackend::DepthTarget(const State& s, uint32_t height, bool title) {
    return EnsureTarget(DepthSurface(s), true, TargetWidth(s), height, title);
}

// EDRAM tiles: 80x16 32-bit samples, 40x16 64-bit
uint32_t VulkanBackend::SpanTiles(const Target& t) const {
    const Edram& sf = t.surface;
    uint32_t tile_w = !t.depth && WideColor(sf.format) ? 40 : 80;
    uint32_t sx = sf.samples == 4 ? 2 : 1;
    uint32_t sy = sf.samples >= 2 ? 2 : 1;
    uint32_t cols = (sf.pitch * sx + tile_w - 1) / tile_w;
    uint32_t rows = (t.height * sy + kTileRows - 1) / kTileRows;
    return cols * rows;
}

void VulkanBackend::ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil,
                                const RECT* rect) {
    if (auto held = span_clears_.find(&t); held != span_clears_.end()) {
        if (rect) {
            ApplySpanClear(t);
        } else {
            uint32_t colors = flags & kClearColors ? kClearColors : 0;
            held->second.flags &= ~(t.depth ? flags & (kClearZ | kClearStencil) : colors);
            if (!held->second.flags) span_clears_.erase(held);
        }
    }
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkClearValue value{};
    if (t.depth) {
        aspect = ((flags & kClearZ) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                 ((flags & kClearStencil) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        if (!aspect) return;
        value.depthStencil = {HostDepth(z), stencil};
    } else {
        if (!(flags & kClearColors)) return;
        for (uint32_t i = 0; i < 4; i++) value.color.float32[i] = i < 3 ? color[i] / t.range : color[i];
    }
    int open = -1;
    for (uint32_t i = 0; i <= kColorSlots && L().rendering; i++) {
        if (L().open[i] == &t.img) open = int(i);
    }
    if (open < 0 && !rect) {
        Transition(t.img, kCopyDest);
        VkImageSubresourceRange range{aspect, 0, 1, 0, 1};
        if (t.depth) {
            vkCmdClearDepthStencilImage(Cmd(), t.img.image, kCopyDest, &value.depthStencil, 1, &range);
        } else {
            vkCmdClearColorImage(Cmd(), t.img.image, kCopyDest, &value.color, 1, &range);
        }
        return;
    }
    if (open < 0) {
        Image* colors[kColorSlots] = {};
        VkImageView views[kColorSlots] = {};
        if (!t.depth) {
            colors[0] = &t.img;
            views[0] = TargetView(t);
        }
        BeginRendering(colors, views, t.depth ? &t.img : nullptr);
        open = t.depth ? int(kColorSlots) : 0;
    }
    RECT area{0, 0, LONG(L().open_w), LONG(L().open_h)};
    RECT r = rect ? *rect : area;
    r = {std::max(r.left, 0L), std::max(r.top, 0L), std::min(r.right, area.right), std::min(r.bottom, area.bottom)};
    VkClearAttachment a{aspect, open < int(kColorSlots) ? uint32_t(open) : 0, value};
    VkClearRect cr{Rect2D(r), 0, 1};
    if (cr.rect.extent.width && cr.rect.extent.height) vkCmdClearAttachments(Cmd(), 1, &a, 1, &cr);
}

// clearing EDRAM clears every target in the range
void VulkanBackend::ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil) {
    uint32_t first = cleared.surface.base;
    uint32_t last = std::min(first + SpanTiles(cleared), kEdramTiles);
    for (auto& [key, t] : targets_) {
        uint32_t base = t.surface.base;
        if (&t == &cleared || t.depth != cleared.depth || base < first || base >= last) continue;
        SpanClear& held = span_clears_[&t];
        held.flags |= flags;
        if (flags & kClearColors) std::copy_n(color, 4, held.color);
        if (flags & kClearZ) held.z = z;
        if (flags & kClearStencil) held.stencil = stencil;
    }
}

void VulkanBackend::ApplySpanClear(Target& t) {
    auto held = span_clears_.find(&t);
    if (held == span_clears_.end()) return;
    SpanClear c = held->second;
    span_clears_.erase(held);
    ClearTarget(t, c.flags, c.color, c.z, c.stencil, nullptr);
}


void VulkanBackend::Adopt(Shader& s, const std::string&) {
    auto& host = s.host[size_t(ShaderTarget::Spirv)];
    if (!host) host = std::make_unique<SpirvShader>();
}

Variant* VulkanBackend::EnsureVariant(Shader* s, const ShaderOptions& opt) {
    LastVariant& last = L().last_variants[s->stage == ShaderStage::Vertex ? 0 : 1];
    if (last.shader != s || std::memcmp(&last.opt, &opt, sizeof(opt)) != 0) {
        std::lock_guard lock(lane_lock_);
        last.variant = FindVariant(s, opt);
        last.shader = s;
        last.opt = opt;
    }
    if (last.variant->building.load(std::memory_order_acquire)) return nullptr;
    return last.variant->spirv.empty() ? nullptr : last.variant;
}

Variant* VulkanBackend::FindVariant(Shader* s, const ShaderOptions& opt) {
    uint64_t key = Hash64(&opt, sizeof(opt), s->hash);
    auto& v = Host(s).variants[key];
    if (v) return v.get();
    v = std::make_unique<Variant>();
    v->source = s;
    v->opt = opt;
    std::string hlsl = TranslateShader(s->stage, s->code.data(), s->code.size(), opt, v->info, ShaderTarget::Spirv);
    const wchar_t* profile = s->stage == ShaderStage::Vertex ? L"vs_6_0" : (opt.barycentrics ? L"ps_6_1" : L"ps_6_0");
    Build(*v, std::move(hlsl), profile);
    return v.get();
}

// from the cache, else on a build thread when async
void VulkanBackend::Build(Variant& v, std::string hlsl, const wchar_t* profile) {
    g_perf.shaders++;
    if (FindHlsl(hlsl, profile, v.spirv, ShaderTarget::Spirv)) {
        v.key = Hash64(v.spirv.data(), v.spirv.size());
    } else if (Async()) {
        v.building = true;
        Post([variant = &v, hlsl = std::move(hlsl), profile] { BuildVariant(*variant, hlsl, profile); });
    } else {
        BuildVariant(v, hlsl, profile);
    }
}

// any thread
VkShaderModule VulkanBackend::Module(const void* code, size_t size) const {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = size;
    ci.pCode = static_cast<const uint32_t*>(code);
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &ci, nullptr, &m) != VK_SUCCESS) LOGE("Vulkan: a shader module failed");
    return m;
}

// dropped with the device; the variant outlives the renderer
VkShaderModule VulkanBackend::Module(Variant& v) {
    if (v.module) return v.module;
    v.module = Module(v.spirv.data(), v.spirv.size());
    if (v.module) moduled_.push_back(&v);
    return v.module;
}

// a recipe's key at an MSAA, without its shaders
PipelineKey VulkanBackend::KeyOf(const RecipeState& r, uint32_t msaa) const {
    PipelineKey k;
    std::copy(std::begin(r.blend), std::end(r.blend), k.blend);
    k.color_mask = r.color_mask;
    k.alpha_to_coverage = Bits(r.color_control, 4, 1);
    for (uint32_t i = 0; i < kColorSlots; i++) {
        k.colors[i] = r.colors[i] ? Vk(DXGI_FORMAT(r.colors[i])) : VK_FORMAT_UNDEFINED;
    }
    k.depth = r.depth ? kDepthFormat : VK_FORMAT_UNDEFINED;
    k.samples = r.samples > 1 ? msaa : 1;
    k.topology = uint32_t(r.topology == 1   ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                          : r.topology == 2 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                            : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    k.wireframe = wireframe_ && Bits(r.su_mode, 3, 2) && Bits(r.su_mode, 5, 3) == 1;
    return k;
}

// null while it builds or when the driver refuses it
VkPipeline VulkanBackend::EnsurePipeline(const PipelineKey& k, const Drawn& drawn, Variant& vs, Variant* ps) {
    Lane& l = L();
    if (l.last_pipeline && std::memcmp(&l.last_key, &k, sizeof(k)) == 0) return l.last_pipeline;
    std::lock_guard lock(lane_lock_);
    l.last_key = k;
    l.last_pipeline = FindPipeline(Hash64(&k, sizeof(k)), k, drawn, vs, ps);
    return l.last_pipeline;
}

// under lane_lock_; async: built aside, draws skipped until made
VkPipeline VulkanBackend::FindPipeline(uint64_t key, const PipelineKey& k, const Drawn& drawn, Variant& vs,
                                       Variant* ps) {
    if (builds_->ready.load(std::memory_order_acquire)) TakeBuilt();
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    if (building_.count(key)) return VK_NULL_HANDLE;
    VkShaderModule vm = Module(vs);
    VkShaderModule pm = ps ? Module(*ps) : VK_NULL_HANDLE;
    if (!vm || (ps && !pm)) return pipelines_[key] = VK_NULL_HANDLE;
    if (drawn.state) {
        uint32_t topology = k.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST  ? 1
                            : k.topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ? 2
                                                                            : 3;
        RecipeState r = RecipeOf(*drawn.state, *drawn.key, *drawn.bound, topology, drawn.strip_cut);
        Recipes::Shared().Record(vs.source, vs.opt, ps ? ps->source : nullptr, ps ? &ps->opt : nullptr, r);
    }
    auto make = [this, k, vm, pm] { return MakePipeline(k, vm, pm); };
    g_perf.pipelines++;
    if (!Async()) {
        pipelines_made_++;
        return pipelines_[key] = make();
    }
    building_.insert(key);
    // ahead of the queued shaders, draws wait on it alone
    Post([builds = builds_, key, make] {
        std::shared_lock lock(builds->lock);
        if (!builds->alive) return;
        VkPipeline p = make();
        std::lock_guard done(builds->done_lock);
        builds->done.emplace_back(key, p);
        builds->ready.store(true, std::memory_order_release);
    }, true);
    return VK_NULL_HANDLE;
}

void VulkanBackend::TakeBuilt() {
    std::lock_guard lock(builds_->done_lock);
    builds_->ready = false;
    for (auto& [key, p] : builds_->done) {
        building_.erase(key);
        pipelines_[key] = p;
        pipelines_made_++;
    }
    builds_->done.clear();
}

constexpr VkDynamicState kDrawDynamic[] = {
    VK_DYNAMIC_STATE_VIEWPORT,          VK_DYNAMIC_STATE_SCISSOR,
    VK_DYNAMIC_STATE_BLEND_CONSTANTS,   VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
    VK_DYNAMIC_STATE_DEPTH_BIAS,        VK_DYNAMIC_STATE_CULL_MODE,
    VK_DYNAMIC_STATE_FRONT_FACE,        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
    VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
    VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP,
    VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
    // last two only with the feature
    VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_BOUNDS,
};

// any thread
VkPipeline VulkanBackend::MakePipeline(const PipelineKey& k, VkShaderModule vs, VkShaderModule ps) const {
    VkPipelineShaderStageCreateInfo stages[2] = {};
    uint32_t n = 0;
    auto stage = [&](VkShaderStageFlagBits bit, VkShaderModule m) {
        stages[n++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, bit, m, "main"};
    };
    stage(VK_SHADER_STAGE_VERTEX_BIT, vs);
    if (ps) stage(VK_SHADER_STAGE_FRAGMENT_BIT, ps);
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VkPrimitiveTopology(k.topology);
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = k.wireframe ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = SampleBits(k.samples);
    ms.alphaToCoverageEnable = k.alpha_to_coverage;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blend[kColorSlots] = {};
    uint32_t colors = 0;
    for (uint32_t i = 0; i < kColorSlots; i++) {
        if (k.colors[i] != VK_FORMAT_UNDEFINED) colors = i + 1;
    }
    for (uint32_t i = 0; i < kTitleTargets; i++) {
        uint32_t b = k.blend[i];
        VkPipelineColorBlendAttachmentState& a = blend[i];
        a.srcColorBlendFactor = BlendFactor(Bits(b, 0, 5));
        a.colorBlendOp = BlendOp(Bits(b, 5, 3));
        a.dstColorBlendFactor = BlendFactor(Bits(b, 8, 5));
        a.srcAlphaBlendFactor = BlendFactor(Bits(b, 16, 5));
        a.alphaBlendOp = BlendOp(Bits(b, 21, 3));
        a.dstAlphaBlendFactor = BlendFactor(Bits(b, 24, 5));
        // one, zero, add on both = no blending
        bool target = k.colors[i] != VK_FORMAT_UNDEFINED;
        a.blendEnable = target && (b & 0x1FFF1FFF) != 0x00010001;
        a.colorWriteMask = target ? Bits(k.color_mask, 4 * i, 4) : 0;
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = colors;
    cb.pAttachments = blend;
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = uint32_t(std::size(kDrawDynamic)) - (depth_bounds_ ? 0 : 2);
    dy.pDynamicStates = kDrawDynamic;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = colors;
    ri.pColorAttachmentFormats = k.colors;
    ri.depthAttachmentFormat = ri.stencilAttachmentFormat = k.depth;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gi.stageCount = n;
    gi.pStages = stages;
    gi.pVertexInputState = &input;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dy;
    gi.layout = draw_layout_;
    VkPipeline out = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, cache_, 1, &gi, nullptr, &out) != VK_SUCCESS) {
        LOGE("Vulkan: pipeline %016llx failed", static_cast<unsigned long long>(Hash64(&k, sizeof(k))));
        out = VK_NULL_HANDLE;
    }
    return out;
}

VkShaderModule VulkanBackend::PassModule(const std::string& hlsl, const wchar_t* profile) {
    VkShaderModule& m = pass_modules_[Hash64(hlsl.data(), hlsl.size(), uint64_t(profile[0]))];
    std::vector<uint8_t> code;
    if (!m && CompileHlsl(hlsl, profile, code, ShaderTarget::Spirv)) m = Module(code.data(), code.size());
    return m;
}

// null when its shaders or the driver refuse
VkPipeline VulkanBackend::MakePassPipeline(const PassPipeline& p) {
    VkShaderModule vs = PassModule(p.vs, L"vs_6_0");
    VkShaderModule ps = PassModule(p.ps, L"ps_6_0");
    if (!vs || !ps) return VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, ps, "main"}};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = p.topology;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = SampleBits(p.samples);
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = kAllChannels;
    blend.blendEnable = p.blend != PassBlend::None;
    blend.srcColorBlendFactor = kPassSrc[size_t(p.blend)];
    blend.dstColorBlendFactor = kPassDest[size_t(p.blend)];
    blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &blend;
    constexpr VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = uint32_t(std::size(dynamic));
    dy.pDynamicStates = dynamic;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &p.format;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gi.stageCount = 2;
    gi.pStages = stages;
    gi.pVertexInputState = &input;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dy;
    gi.layout = pass_layout_;
    VkPipeline out = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, cache_, 1, &gi, nullptr, &out) != VK_SUCCESS) out = VK_NULL_HANDLE;
    return out;
}

VkPipeline VulkanBackend::EnsurePass(Pass p, VkFormat format, uint32_t samples) {
    uint64_t key = uint64_t(p) | uint64_t(format) << 8 | uint64_t(samples) << 40;
    auto [it, added] = pass_pipelines_.try_emplace(key, VK_NULL_HANDLE);
    if (!added) return it->second;
    static const char* const kEntries[] = {"resolve", "resolve", "resolve", "blit", "hdr10"};
    std::string defs = std::string("#define MS ") + (p == Pass::ResolveMs ? "1" : "0") + "\n#define FILTER " +
                       (p == Pass::ResolveFilter ? "1" : "0") + "\n" + (p == Pass::ResolveFilter ? kShownHlsl : "");
    std::string body = p == Pass::Hdr10 ? std::string(kHdr10Hlsl) : defs + kPassHlsl;
    std::string vs = PassSource(body.c_str(), "vs");
    std::string ps = PassSource(body.c_str(), kEntries[size_t(p)]);
    it->second = MakePassPipeline({vs, ps, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, format, samples, PassBlend::None});
    if (!it->second) LOGE("Vulkan: the %s pass's pipeline failed", kEntries[size_t(p)]);
    return it->second;
}

VkPipeline VulkanBackend::EnsurePassPipeline(const PassInfo& p, VkFormat format, uint32_t samples) {
    const uint32_t into[3] = {uint32_t(format), uint32_t(p.blend), samples};
    auto [it, added] = pass_pipelines_.try_emplace(Hash64(into, sizeof(into), PassSourceHash(p)), VK_NULL_HANDLE);
    if (!added) return it->second;
    std::string vs = PassSource(p.hlsl, p.vs);
    std::string ps = PassSource(p.hlsl, p.ps);
    it->second = MakePassPipeline({vs, ps, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, format, samples, p.blend});
    if (!it->second) LOGE("Vulkan: the game's %s pass failed", p.ps);
    return it->second;
}

// c in b0, linear sampler s0
void VulkanBackend::RunPass(Pass p, Image& dst, VkImageView dst_view, VkFormat dst_format, VkImageView src,
                            const PassConstants& c, const VkViewport& vp, const RECT& scissor, uint32_t samples,
                            uint32_t level, const GammaRamp* ramp) {
    VkPipeline pipeline = EnsurePass(p, dst_format, samples);
    VkDeviceSize bytes = sizeof(c) + (ramp ? sizeof(ramp->entries) : 0);
    Alloc cb = Take(ConstRing(), bytes, ubo_align_);
    if (!pipeline || !cb.cpu) return;
    std::memcpy(cb.cpu, &c, sizeof(c));
    if (ramp) std::memcpy(cb.cpu + sizeof(c), ramp->entries, sizeof(ramp->entries));
    BeginRendering(dst, dst_view, level);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    SetViewport(vp.x, vp.y, vp.width, vp.height);
    VkRect2D sc = Rect2D(scissor);
    vkCmdSetScissor(Cmd(), 0, 1, &sc);
    VkDescriptorBufferInfo buffer{cb.buffer, cb.offset, bytes};
    VkDescriptorImageInfo view{VK_NULL_HANDLE, src, kReadOnly};
    VkDescriptorImageInfo sampler{linear_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet w[3] = {};
    for (VkWriteDescriptorSet& x : w) {
        x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        x.descriptorCount = 1;
    }
    w[0].dstBinding = 0;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w[0].pBufferInfo = &buffer;
    w[1].dstBinding = kSpirvPassTexture;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[1].pImageInfo = &view;
    w[2].dstBinding = kSpirvPassSampler;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[2].pImageInfo = &sampler;
    vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pass_layout_, 0, 3, w);
    vkCmdDraw(Cmd(), 4, 1, 0, 0);
    Unbind();
}


Resolved* VulkanBackend::FindResolved(const xenos::TextureFetch& t, const TextureBinding& b, ShaderStage stage,
                                      uint32_t slot) {
    uint64_t key = 0;
    if (hooks_) hooks_->Sample(t.base, stage, slot, key);
    auto resolved = resolved_.find(ResolvedKey(t.base, key));
    if (resolved == resolved_.end()) return nullptr;
    Resolved* r = &resolved->second;
    // sizes take turns at an address, match the fetch's
    if (r->width != t.width || r->height != t.height) {
        auto [first, last] = spare_resolved_.equal_range(resolved->first);
        auto spare = std::find_if(first, last, [&](const auto& e) {
            return e.second.width == t.width && e.second.height == t.height;
        });
        if (spare != last) r = &spare->second;
    }
    r->used = presents_;
    if (!r->img.image) return nullptr;
    // BC fetch never reads a resolve: address reused
    bool blocks = xenos::Info(t.format).block > 1 && r->copied != int32_t(t.format);
    bool cube = b.dimension == uint8_t(xenos::Dimension::Cube);
    bool fits = r->faces > 1 ? cube : b.dimension <= 1 || FlatFetch(b, t);
    return fits && !blocks ? r : nullptr;
}

// what the hooks' Sampled makes of each texture the stage binds
void VulkanBackend::TexFlags(const State& s, const ShaderInfo& info, ShaderStage stage, uint8_t flags[32]) {
    for (uint32_t i = 0; i < info.textures.size() && i < 32; i++) {
        uint32_t fetch[6];
        ReadFetch(s, info.textures[i].fetch, fetch);
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        bool resolve = FindResolved(t, info.textures[i], stage, i) != nullptr;
        Texture* tex = resolve ? nullptr : FrameTexture(fetch, t);
        hooks_->Sampled(t, resolve, tex ? tex->flags : 0, flags[i]);
    }
}

// null reads zero; resolve: the one it reads, when given
VkImageView VulkanBackend::TextureView(const TextureBinding& b, const uint32_t fetch[6], ShaderStage stage,
                                       uint32_t slot, const Resolved** resolve) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    uint32_t swizzle = Swizzle(t);
    if (Resolved* r = FindResolved(t, b, stage, slot)) {
        if (resolve) *resolve = r;
        Transition(r->img, kReadOnly);
        return View(r->img, r->faces > 1 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D, swizzle);
    }
    Texture* tex = FrameTexture(fetch, t);
    if (tex && tex->swap) tex = tex->swap;
    if (!tex || !tex->img.image) return VK_NULL_HANDLE;
    bool flat = FlatFetch(b, t);
    uint32_t dim = flat ? uint32_t(xenos::Dimension::D2) : b.dimension;
    if (DeepFetch(b, t)) dim = uint32_t(xenos::Dimension::D3);
    bool fits = (dim != 3 || tex->cube) && (dim != 2 || tex->volume || flat);
    if (!fits) return VK_NULL_HANDLE;
    VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D;
    if (dim == 3) type = VK_IMAGE_VIEW_TYPE_CUBE;
    if (dim == 2 && tex->volume) type = VK_IMAGE_VIEW_TYPE_3D;
    if (type == VK_IMAGE_VIEW_TYPE_2D && tex->volume) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("Vulkan: a volume read as 2D reads zero");
        return VK_NULL_HANDLE;
    }
    return View(tex->img, type, swizzle);
}

Texture* VulkanBackend::EnsureTexture(const xenos::TextureFetch& t) {
    tex_epoch_++;
    if (!t.base || xenos::Info(t.format).convert == xenos::Convert::Unsupported) return nullptr;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    if (levels.empty() || Vk(HostTextureFormat(t)) == VK_FORMAT_UNDEFINED) return nullptr;
    uint64_t key = Hash64(&levels[0], levels.size() * sizeof(xenos::Level),
                          uint64_t(t.format) | uint64_t(t.dimension) << 8 | uint64_t(t.depth) << 16 |
                              uint64_t(HostTextureFormat(t)) << 32);
    Texture& tex = textures_[key];
    if (!tex.img.image) {
        tex.levels = uint32_t(levels.size());
        if (!MakeTexture(tex, t)) {
            textures_.erase(key);
            return nullptr;
        }
        tex.checked = ~0ull;
        tex.guest = t;
        tex.guest_levels = xenos::TrimTail(t, levels);
    }
    if (tex.checked != presents_) {
        tex.checked = presents_;
        if (!Unwritten(tex)) CheckBytes(tex, t);
    }
    if (tex.pack_gen != texturedumper::Generation()) LatchPackKey(tex, t);
    if (tex.pack_key) LatchPackImage(tex);
    return &tex;
}

// BC textures are whole blocks; cubes and stacks are layers
bool VulkanBackend::MakeTexture(Texture& tex, const xenos::TextureFetch& t) {
    tex.format = HostTextureFormat(t);
    tex.cube = t.dimension == xenos::Dimension::Cube;
    tex.volume = t.dimension == xenos::Dimension::D3;
    uint32_t block = xenos::Info(t.format).host_block;
    ImageDesc d;
    d.format = Vk(tex.format);
    d.w = (t.width + block - 1) / block * block;
    d.h = (t.height + block - 1) / block * block;
    d.levels = tex.levels;
    if (tex.volume) {
        d.depth = std::max(t.depth, 2u);
    } else {
        d.layers = std::max(t.depth, 1u);
        d.cube = tex.cube && d.layers == 6;
    }
    return CreateImage(d, tex.img);
}

void VulkanBackend::LatchPackKey(Texture& tex, const xenos::TextureFetch& t) {
    tex.pack_gen = texturedumper::Generation();
    tex.swap = nullptr;
    tex.pack_key = 0;
    if (!texturedumper::Covers(t, tex.format)) return;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    texturedumper::Image img{tex.format, t.width, t.height, std::vector<texturedumper::Level>(1)};
    xenos::LoadLevel(Guest(0), t, levels[0], 0, img.levels[0].px, img.levels[0].pitch);
    uint64_t key = texturedumper::Key(t, img.levels[0]);
    if (texturedumper::WantsDump(key)) {
        img.levels.resize(levels.size());
        for (size_t l = 1; l < levels.size(); l++) {
            xenos::LoadLevel(Guest(0), t, levels[l], 0, img.levels[l].px, img.levels[l].pitch);
        }
        texturedumper::Dump(key, std::move(img));
    }
    // dumping alone keys the bytes too
    if (texturedumper::Replacing()) tex.pack_key = key;
}

// textures with the same bytes share one
void VulkanBackend::LatchPackImage(Texture& tex) {
    auto it = pack_textures_.find(tex.pack_key);
    if (it == pack_textures_.end()) {
        texturedumper::Image img;
        texturedumper::Lookup got = texturedumper::Take(tex.pack_key, img);
        if (got == texturedumper::Lookup::Loading) return;
        if (got == texturedumper::Lookup::None) {
            tex.pack_key = 0;
            return;
        }
        it = pack_textures_.try_emplace(tex.pack_key).first;
        CreatePackTexture(it->second, img);
    }
    if (it->second.img.image) tex.swap = &it->second;
    tex.pack_key = 0;
}

void VulkanBackend::CreatePackTexture(Texture& r, const texturedumper::Image& img) {
    r.format = img.format;
    r.levels = uint32_t(img.levels.size());
    ImageDesc d;
    d.format = Vk(img.format);
    d.w = img.width;
    d.h = img.height;
    d.levels = r.levels;
    if (d.format == VK_FORMAT_UNDEFINED || !CreateImage(d, r.img)) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    UploadTransition(r.img, kCopyDest);
    for (uint32_t l = 0; l < r.levels; l++) {
        const texturedumper::Level& level = img.levels[l];
        UploadLevel(r.img, 0, l, level.px.data(), level.pitch, level.px.size(), 1);
    }
    UploadTransition(r.img, kReadOnly);
}

// pack changed: images made again when drawn
void VulkanBackend::ReleasePackTextures() {
    tex_epoch_++;
    for (auto& [key, t] : pack_textures_) Retire(t.img);
    pack_textures_.clear();
    Unbind();
}

// rehashed and uploaded on change
void VulkanBackend::CheckBytes(Texture& tex, const xenos::TextureFetch& t) {
    bool watching = false;
    if (tex.stable >= kWatchAfter) {
        watching = WatchPages(tex);
        if (!watching) tex.stable = 0;
    }
    uint64_t h = !watching && tex.hashed_for == presents_ ? NextHash(tex) : GuestHash(t, tex.guest_levels);
    if (h == tex.hash) {
        tex.stable++;
        return;
    }
    tex.hash = h;
    tex.stable = 0;
    UploadTexture(tex, t);
    tex.pack_gen = 0;
}

void TakeHash(Texture& tex) {
    uint32_t waiting = kHashWaiting;
    if (!tex.next_state.compare_exchange_strong(waiting, kHashTaken)) return;
    tex.next_hash = GuestHash(tex.guest, tex.guest_levels);
    tex.next_state.store(kHashDone, std::memory_order_release);
}

uint64_t VulkanBackend::NextHash(Texture& tex) {
    TakeHash(tex);
    while (tex.next_state.load(std::memory_order_acquire) != kHashDone) std::this_thread::yield();
    return tex.next_hash;
}

// hashed for the next frame on pool threads
void VulkanBackend::HashAhead() {
    pool_.Wait();
    hash_ahead_.clear();
    for (auto& [fetch, tex] : frame_textures_) {
        if (!tex || tex->hashed_for == presents_ || Unwritten(*tex)) continue;
        tex->hashed_for = presents_;
        tex->next_state.store(kHashWaiting, std::memory_order_relaxed);
        hash_ahead_.push_back(tex);
    }
    pool_.Start(hash_ahead_.size(), hash_job_);
}

Texture* VulkanBackend::FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::array<uint32_t, 6> key;
    std::copy(fetch, fetch + 6, key.begin());
    // uploads nothing in a batch lane
    if (t_lane_) {
        auto found = frame_textures_.find(key);
        return found == frame_textures_.end() ? nullptr : found->second;
    }
    auto [it, added] = frame_textures_.try_emplace(key, nullptr);
    if (added) it->second = EnsureTexture(t);
    return it->second;
}

void VulkanBackend::UploadTexture(Texture& tex, const xenos::TextureFetch& t) {
    tex_epoch_++;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    bool volume = tex.volume;
    uint32_t faces = volume ? 1 : std::max(t.depth, 1u);
    std::vector<uint8_t> rows;
    std::vector<uint8_t> planes;
    tex.flags = 0;
    g_perf.tex_uploads++;
    const uint8_t* memory = Guest(0);
    UploadTransition(tex.img, kCopyDest);
    for (uint32_t face = 0; face < faces; face++) {
        for (uint32_t l = 0; l < levels.size() && l < tex.levels; l++) {
            uint32_t pitch = 0;
            if (!volume) {
                xenos::LoadLevel(memory, t, levels[l], face, rows, pitch);
                if (hooks_) hooks_->Decoded(t, face, l, rows, pitch, tex.flags);
                UploadLevel(tex.img, face, l, rows.data(), pitch, rows.size(), 1);
                continue;
            }
            uint32_t depth = std::max(tex.img.depth >> l, 1u);
            planes.clear();
            for (uint32_t z = 0; z < depth && z < t.depth; z++) {
                xenos::LoadLevel(memory, t, levels[l], z, rows, pitch);
                if (hooks_) hooks_->Decoded(t, z, l, rows, pitch, tex.flags);
                planes.insert(planes.end(), rows.begin(), rows.end());
            }
            UploadLevel(tex.img, 0, l, planes.data(), pitch, planes.size(), depth);
        }
    }
    UploadTransition(tex.img, kReadOnly);
}

void VulkanBackend::UploadLevel(Image& img, uint32_t layer, uint32_t level, const uint8_t* px, uint32_t pitch,
                                size_t bytes, uint32_t slices) {
    uint32_t block = BlockFormat(img.format) ? 4 : 1;
    uint32_t texel = TexelBytes(img.format);
    uint32_t w = std::max(img.w >> level, 1u);
    uint32_t h = std::max(img.h >> level, 1u);
    if (!pitch || !bytes || !slices) return;
    uint32_t rows = uint32_t(bytes / slices / pitch);
    uint32_t row_texels = pitch / texel * block;
    if (row_texels < w || rows * block < h) return;
    Alloc stage = Take(CurrentFrame().stage, bytes, 16);
    if (!stage.cpu) return;
    std::memcpy(stage.cpu, px, bytes);
    g_perf.tex_bytes += bytes;
    VkBufferImageCopy c{};
    c.bufferOffset = stage.offset;
    c.bufferRowLength = row_texels;
    c.bufferImageHeight = rows * block;
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
    c.imageExtent = {w, h, std::min(slices, std::max(img.depth >> level, 1u))};
    vkCmdCopyBufferToImage(UploadCmd(), stage.buffer, img.image, kCopyDest, 1, &c);
}

// instruction filters override the fetch constant's
VkSampler VulkanBackend::Sampler(const TextureBinding& b, const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    uint32_t mag = b.mag != kFilterFromFetch ? b.mag : t.mag_filter;
    uint32_t min = b.min != kFilterFromFetch ? b.min : t.min_filter;
    uint32_t mip = b.mip != kFilterFromFetch ? b.mip : t.mip_filter;
    if (Stretched(t)) min = mag = 1;
    // linear mipped only: depth maps and resolves keep theirs
    bool mipped = t.mip_base && t.mip_max && mip != 2;
    // 0 off, else 2-16
    uint32_t level = std::min<uint32_t>(std::bit_width(std::max(app::Get().aniso, 1u)), 5);
    uint32_t aniso = (min & 1) && mipped && aniso_ ? level : 0;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = mag & 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.minFilter = min & 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.mipmapMode = mip == 1 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    if (aniso > 1) {
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = std::min(float(1u << (aniso - 1)), props_.limits.maxSamplerAnisotropy);
    }
    si.addressModeU = AddressMode(t.clamp[0], mirror_once_);
    si.addressModeV = AddressMode(t.clamp[1], mirror_once_);
    si.addressModeW = AddressMode(t.clamp[2], mirror_once_);
    float bias = std::clamp(t.lod_bias / 32.0f, -props_.limits.maxSamplerLodBias, props_.limits.maxSamplerLodBias);
    si.mipLodBias = bias;
    si.minLod = float(t.mip_min);
    // base map filter samples mip_min alone
    si.maxLod = mip == 2 ? float(t.mip_min) + 0.25f : float(t.mip_max);
    // black, white, two YCbCr blacks (custom border colour)
    static constexpr float kBorders[4][4] = {{0, 0, 0, 0}, {1, 1, 1, 1}, {0.5f, 0, 0.5f, 0}, {0, 0.5f, 0.5f, 0}};
    uint32_t border = fetch[5] & 3;
    si.borderColor = border == 1 ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    VkSamplerCustomBorderColorCreateInfoEXT custom{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    bool reads_border = si.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                        si.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                        si.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if (border >= 2 && reads_border && custom_border_) {
        std::copy_n(kBorders[border], 4, custom.customBorderColor.float32);
        si.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
        si.pNext = &custom;
    }
    uint64_t key = Hash64(&si.magFilter, offsetof(VkSamplerCreateInfo, unnormalizedCoordinates) -
                                             offsetof(VkSamplerCreateInfo, magFilter), border);
    if (t_lane_) {
        auto found = samplers_.find(key);
        return found == samplers_.end() || !found->second ? point_ : found->second;
    }
    auto [it, added] = samplers_.try_emplace(key, VK_NULL_HANDLE);
    if (added && vkCreateSampler(device_, &si, nullptr, &it->second) != VK_SUCCESS) it->second = VK_NULL_HANDLE;
    return it->second ? it->second : point_;
}

VkDescriptorSet VulkanBackend::BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage,
                                            uint32_t slots) {
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    Lane::SharedSet& shared = L().shared_sets[side];
    if (t_lane_ && s.fetch && s.fetch == shared.fetch && &info == shared.info && L().stage_sets[side].set)
        return L().stage_sets[side].set;
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    VkImageView views[kPsTextures] = {};
    VkSampler samplers[kPsTextures] = {};
    for (uint32_t i = 0; i < slots; i++) {
        views[i] = dummy_[0].view;
        samplers[i] = point_;
    }
    ResolveShift resolves;
    for (uint32_t i = 0; i < used; i++) {
        const TextureBinding& b = info.textures[i];
        uint32_t fetch[6];
        ReadFetch(s, b.fetch, fetch);
        Lane::TexSlot& slot = L().tex_slots[side][i];
        if (slot.binding == &b && slot.epoch == tex_epoch_ && std::memcmp(slot.fetch, fetch, sizeof(fetch)) == 0) {
            views[i] = slot.view;
            samplers[i] = slot.sampler;
            AddResolves(resolves, slot.resolve);
            continue;
        }
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        uint32_t dim = FlatFetch(b, t) ? uint32_t(xenos::Dimension::D2) : b.dimension;
        const Resolved* resolve = nullptr;
        VkImageView view = TextureView(b, fetch, stage, i, &resolve);
        if (!view) view = dim == 3 ? dummy_[2].view : (dim == 2 ? dummy_[1].view : dummy_[0].view);
        slot.resolve = {};
        bool copy = resolve && SceneCopy(resolve->width, resolve->height, resolve->faces);
        if (copy && !xenos::IsDepthFormat(t.format)) slot.resolve.copies = 1u << i;
        // one held at 1x is read as a title texture
        if (resolve && resolve->faces == 1 && (resolve->scale != 1 || scale_ == 1)) {
            float scale = resolve->half_centres ? 1 : resolve->scale;
            AddResolve(slot.resolve, i, scale, PointFiltered(b, t), xenos::IsDepthFormat(t.format));
        }
        AddResolves(resolves, slot.resolve);
        views[i] = view;
        samplers[i] = Sampler(b, fetch);
        slot.binding = &b;
        std::copy(fetch, fetch + 6, slot.fetch);
        slot.epoch = tex_epoch_;
        slot.view = views[i];
        slot.sampler = samplers[i];
    }
    L().draw_resolves[side] = resolves;
    StageSet& last = L().stage_sets[side];
    bool same = last.set && last.frame == frame_ && std::memcmp(last.views, views, sizeof(views)) == 0 &&
                std::memcmp(last.samplers, samplers, sizeof(samplers)) == 0;
    shared = {t_lane_ ? s.fetch : nullptr, &info};
    if (same) return last.set;
    VkDescriptorSet set = NewSet(draw_layouts_[1 + side]);
    if (!set) {
        shared = {};
        return VK_NULL_HANDLE;
    }
    VkDescriptorImageInfo images[kPsTextures];
    VkDescriptorImageInfo sampler_infos[kPsTextures];
    for (uint32_t i = 0; i < slots; i++) {
        images[i] = {VK_NULL_HANDLE, views[i], kReadOnly};
        sampler_infos[i] = {samplers[i], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    }
    VkWriteDescriptorSet w[2] = {};
    for (VkWriteDescriptorSet& x : w) {
        x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        x.dstSet = set;
        x.descriptorCount = slots;
    }
    w[0].dstBinding = 0;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = images;
    w[1].dstBinding = kSpirvSamplerBinding;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[1].pImageInfo = sampler_infos;
    vkUpdateDescriptorSets(device_, 2, w, 0, nullptr);
    std::memcpy(last.views, views, sizeof(views));
    std::memcpy(last.samplers, samplers, sizeof(samplers));
    last.set = set;
    last.frame = frame_;
    return set;
}


void VulkanBackend::FillKeyStates(const State& s, float scale, StateKey& k) const {
    for (uint32_t i = 0; i < 4; i++) k.blend[i] = s.Reg(i == 0 ? kRbBlendControl0 : kRbBlendControl1 + i - 1);
    k.color_mask = s.Reg(kRbColorMask);
    k.color_control = s.Reg(kRbColorControl) & 0x10;
    k.depth_control = PipelineDepthControl(s.Reg(kRbDepthControl));
    uint32_t sr = s.Reg(kRbStencilRefMask);
    if (Bits(k.depth_control, 0, 1)) k.stencil = Bits(sr, 8, 8) | Bits(sr, 16, 8) << 8;
    k.su_mode = s.Reg(kPaSuScModeCntl) & 0x9FFF;
    if (Bits(k.su_mode, 11, 2)) {
        // console slope per 1/16 guest pixel, host per host pixel
        k.poly_offset[0] = s.RegF(kPaSuPolyOffsetFrontScale) / 16 * scale;
        if (!g_title_depth) k.poly_offset[1] = s.RegF(kPaSuPolyOffsetFrontScale + 1);
    }
}

bool VulkanBackend::BindTargets(const State& s, const ShaderInfo& ps, Bound& b) {
    if (t_lane_) {
        const PreparedDraw& p = prepared_[t_lane_->at];
        if (!p.ok) return false;
        b = p.bound;
        BeginRendering(p.targets.colors, p.targets.views, p.targets.depth);
        return true;
    }
    TargetSet t;
    if (!FindTargets(s, ps, b, t)) return false;
    BeginRendering(t.colors, t.views, t.depth);
    return true;
}

bool VulkanBackend::FindTargets(const State& s, const ShaderInfo& ps, Bound& b, TargetSet& out) {
    uint32_t height = TargetHeight(s);
    Target* rts[kTitleTargets] = {};
    b = {TargetWidth(s), height, scale_};
    bool tested = DepthTested(s.Reg(kRbDepthControl));
    bool any = false;
    for (uint32_t i = 0; i < kTitleTargets; i++) {
        if (!(ps.exports >> i & 1) || !Bits(s.Reg(kRbColorMask), 4 * i, 4)) continue;
        rts[i] = ColorTarget(s, i, height, tested);
        any = any || rts[i];
        if (rts[i] && !b.rt) b.rt = rts[i];
    }
    bool title = scale_ < 1 && b.rt && b.rt->scale == 1;
    Target* ds = Bits(s.Reg(kRbDepthControl), 0, 3) ? DepthTarget(s, height, title) : nullptr;
    if (!any && !ds) return false;
    for (Target* t : rts) {
        if (t) ApplySpanClear(*t);
    }
    if (ds) ApplySpanClear(*ds);
    out = {};
    for (uint32_t i = 0; i < kTitleTargets; i++) {
        if (!rts[i]) continue;
        out.colors[i] = &rts[i]->img;
        out.views[i] = TargetView(*rts[i]);
        b.color[i] = rts[i];
        b.colors[i] = rts[i]->attach_format;
    }
    b.ds = ds;
    out.depth = ds ? &ds->img : nullptr;
    b.scale = b.rt ? b.rt->scale : ds->scale;
    b.samples = b.rt ? b.rt->samples : ds->samples;
    return true;
}

// byte order fixed
StillDraw VulkanBackend::PlaceStill(const DrawArgs& a, const ShaderInfo& vs) {
    constexpr VkBufferUsageFlags kUsage = kChunkUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (still_failed_) return {};
    if (!still_buffer_.buffer &&
        !CreateBuffer(kStillBytes, kUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, still_buffer_)) {
        still_failed_ = true;
        LOGR("Vulkan: no memory for still buffers");
        return {};
    }
    D3D_PRIMITIVE_TOPOLOGY topo;
    auto store = [this](uint32_t at, const void* bytes, uint32_t size) { StoreStill(at, bytes, size); };
    return still_.Place(a, vs, DirectTopology(a.prim, topo), presents_, store);
}

void VulkanBackend::StoreStill(uint32_t at, const void* bytes, uint32_t size) {
    Alloc stage = Take(CurrentFrame().stage, size, 4);
    if (!stage.cpu) return;
    std::memcpy(stage.cpu, bytes, size);
    VkBufferCopy c{stage.offset, at, size};
    vkCmdCopyBuffer(UploadCmd(), stage.buffer, still_buffer_.buffer, 1, &c);
    still_stored_ = true;
}

bool VulkanBackend::StillIndices(uint32_t& count, uint32_t& min, uint32_t& max) {
    const StillDraw& d = L().still;
    if (!d.indices) return false;
    count = d.count;
    min = d.min;
    max = d.max;
    L().index_buffer = still_buffer_.buffer;
    L().index_offset = d.index_at;
    return true;
}

bool VulkanBackend::UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max) {
    uint32_t format = uint32_t(a.index32) | a.index_endian << 1;
    KeptIndices& kept = L().kept_indices[KeptSlot(a.indices, a.count, format)];
    bool same = kept.epoch == L().upload_epoch && kept.data == a.indices && kept.count == a.count &&
                kept.format == format;
    if (a.IndicesStay() && same) {
        min = kept.min;
        max = kept.max;
        L().index_offset = kept.offset;
        return true;
    }
    Alloc ib = Take(DataRing(), a.count * 4, 4);
    if (!ib.cpu) return false;
    auto* out = reinterpret_cast<uint32_t*>(ib.cpu);
    xenos::Endian e = xenos::Endian(a.index_endian);
    bool swap16 = e == xenos::Endian::Swap8In16;
    IndexRange r = a.index32 ? CopyIndices32(a.indices, a.count, e, out)
                             : CopyIndices16(a.indices, a.count, swap16, out);
    if (r.min > r.max) return false;
    min = r.min;
    max = r.max;
    L().index_buffer = ib.buffer;
    L().index_offset = ib.offset;
    if (a.IndicesStay()) kept = {a.indices, a.count, format, L().upload_epoch, uint32_t(ib.offset), min, max};
    return true;
}

// fans, quads and loops made lists
bool VulkanBackend::UploadIndices(const DrawArgs& a, VkPrimitiveTopology& topo, uint32_t& count, uint32_t& min,
                                  uint32_t& max) {
    count = a.count;
    L().index_buffer = DataRing().chunks.empty() ? VK_NULL_HANDLE : DataRing().chunks[DataRing().at].buffer;
    D3D_PRIMITIVE_TOPOLOGY direct;
    if (a.indices && DirectTopology(a.prim, direct)) {
        switch (a.prim) {
            case kPrimLineList: topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
            case kPrimLineStrip: topo = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
            case kPrimTriangleStrip: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
            default: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
        }
        return count && (StillIndices(count, min, max) || UploadDirectIndices(a, min, max));
    }
    if (StillIndices(count, min, max)) {
        topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        return true;
    }
    std::vector<uint32_t>& src = L().index_src;
    src.resize(a.count);
    if (a.indices && a.index32) {
        std::memcpy(src.data(), a.indices, size_t(a.count) * 4);
        xenos::SwapEndian(reinterpret_cast<uint8_t*>(src.data()), size_t(a.count) * 4, xenos::Endian(a.index_endian));
    } else if (a.indices) {
        // only 8in16 stays within a 16-bit index
        bool swap = xenos::Endian(a.index_endian) == xenos::Endian::Swap8In16;
        for (uint32_t i = 0; i < a.count; i++) {
            uint16_t v;
            std::memcpy(&v, a.indices + i * 2, 2);
            if (swap) v = __builtin_bswap16(v);
            src[i] = v == 0xFFFF ? 0xFFFFFFFF : v;
        }
    } else {
        for (uint32_t i = 0; i < a.count; i++) src[i] = a.start + i;
    }
    std::vector<uint32_t>& out = L().index_out;
    out.clear();
    switch (a.prim) {
        case kPrimPointList:
            // a quad a point, the corner in the index's low 3 bits
            topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            for (uint32_t v : src) {
                if (v == 0xFFFFFFFF) continue;
                for (uint32_t c = 0; c < 6; c++) out.push_back(v << 3 | c);
            }
            break;
        case kPrimLineList: topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
        case kPrimLineStrip: topo = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
        case kPrimTriangleStrip: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
        case kPrimLineLoop:
            topo = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
            if (!src.empty()) src.push_back(src[0]);
            break;
        case kPrimTriangleFan:
            topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            for (uint32_t i = 1; i + 1 < src.size(); i++) out.insert(out.end(), {src[0], src[i], src[i + 1]});
            break;
        case kPrimQuadList:
            topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            for (uint32_t i = 0; i + 3 < src.size(); i += 4) {
                out.insert(out.end(), {src[i], src[i + 1], src[i + 2], src[i], src[i + 2], src[i + 3]});
            }
            break;
        case kPrimTriangleList: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
        default:
            static bool logged = false;
            if (!std::exchange(logged, true)) LOGR("Vulkan: primitive type %u left out", a.prim);
            return false;
    }
    const std::vector<uint32_t>& list = out.empty() ? src : out;
    count = uint32_t(list.size());
    if (!count) return false;
    min = UINT32_MAX;
    max = 0;
    for (uint32_t v : list) {
        if (v == 0xFFFF || v == 0xFFFFFFFF) continue;
        if (a.prim == kPrimPointList) v >>= 3;
        min = std::min(min, v);
        max = std::max(max, v);
    }
    if (min > max) return false;
    Alloc ib = Take(DataRing(), list.size() * 4, 4);
    if (!ib.cpu) return false;
    std::memcpy(ib.cpu, list.data(), list.size() * 4);
    L().index_buffer = ib.buffer;
    L().index_offset = ib.offset;
    return true;
}

// raw: the vertex shader decodes them
void VulkanBackend::UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max) {
    std::vector<VertexFetchConstant>& fetch = L().stream_consts;
    fetch.assign(std::max<size_t>(vs.fetches.size(), 1), {});
    if (L().still.vertices) {
        for (size_t k = 0; k < vs.fetches.size(); k++) {
            fetch[k] = a.streams[k].fetch;
            fetch[k].format |= a.streams[k].endian << 8;
            fetch[k].address += L().still.streams[k];
        }
        BindBuffer(kCbFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
        return;
    }
    if (L().direct) {
        for (size_t k = 0; k < vs.fetches.size(); k++) {
            const StreamFetch& sf = a.streams[k];
            VertexFetchConstant c = sf.fetch;
            c.format |= sf.endian << 8;
            c.address += mem::PhysicalFromVirtual(uint32_t(sf.data - mem::Base())) - sf.first;
            fetch[k] = c;
        }
        BindBuffer(kCbFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
        return;
    }
    auto& copied = L().stream_copies;
    copied.clear();
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        VertexFetchConstant c = sf.fetch;
        c.format |= sf.endian << 8;
        uint32_t stride = std::max(c.stride, 4u);
        auto key = std::make_pair(sf.data, stride);
        auto it = std::find_if(copied.begin(), copied.end(), [&](const auto& c) { return c.first == key; });
        if (it == copied.end()) {
            // computed indices may read any vertex
            int64_t low = vs.fetch_anywhere ? 0 : std::max<int64_t>(int64_t(min) + a.base_vertex, 0);
            int64_t high = vs.fetch_anywhere ? UINT32_MAX : std::max<int64_t>(int64_t(max) + a.base_vertex + 1, 0);
            uint64_t first = std::max<uint64_t>(uint64_t(low) * stride, sf.first);
            uint64_t end = std::min<uint64_t>(uint64_t(high) * stride, sf.size);
            uint64_t bytes = end > first ? end - first : 0;
            KeptVertices& kept = L().kept_vertices[KeptSlot(sf.data, first, end)];
            bool same = kept.epoch == L().upload_epoch && kept.data == sf.data && kept.first == first &&
                        kept.end == end;
            if (a.fenced && same) {
                copied.emplace_back(key, uint32_t(kept.offset - first));
            } else {
                Alloc v = Take(DataRing(), std::max<uint64_t>(bytes, 16), ssbo_align_);
                if (a.fenced) kept = {sf.data, first, end, L().upload_epoch, uint32_t(v.offset)};
                if (bytes && v.cpu) std::memcpy(v.cpu, sf.data + (first - sf.first), size_t(bytes));
                copied.emplace_back(key, uint32_t(v.offset - first));
            }
            it = copied.end() - 1;
        }
        c.address += it->second;
        fetch[k] = c;
    }
    BindBuffer(kCbFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
}

void VulkanBackend::BindBuffer(uint32_t slot, const void* data, uint32_t size) {
    Held& h = L().held[slot];
    bool same = h.epoch == L().const_epoch_now && h.bytes.size() == size && std::memcmp(h.bytes.data(), data, size) == 0;
    if (!same) {
        Alloc a = Take(ConstRing(), size, ubo_align_, kCbRange[slot]);
        if (a.cpu) std::memcpy(a.cpu, data, size);
        auto* p = static_cast<const uint8_t*>(data);
        h.bytes.assign(p, p + size);
        h.offset = uint32_t(a.offset);
        h.epoch = L().const_epoch_now;
    }
    L().offsets[slot] = h.offset;
}

// only the blocks the shader reads, swapped
void VulkanBackend::BindFloats(ShaderStage stage, const uint8_t* be, const uint64_t (&read)[2]) {
    constexpr uint32_t kBlock = 32;
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint32_t slot = side == 0 ? kCbFloats : kCbPsFloats;
    uint64_t(&held)[2] = L().const_held[side];
    bool same = L().const_valid[side] && L().const_epoch[side] == L().const_epoch_now && !(read[0] & ~held[0]) &&
                !(read[1] & ~held[1]);
    for (uint32_t w = 0; w < 2 && same; w++) {
        for (uint64_t m = read[w]; m && same; m &= m - 1) {
            uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
            same = std::memcmp(L().const_last[side] + at, be + at, kBlock) == 0;
        }
    }
    if (!same) {
        uint32_t hi = 0;
        if (read[0] | read[1]) hi = read[1] ? 128 - std::countl_zero(read[1]) : 64 - std::countl_zero(read[0]);
        uint32_t end = std::max(hi * kBlock, kBlock);
        Alloc a = Take(ConstRing(), end, ubo_align_, kConstBytes);
        for (uint32_t w = 0; w < 2 && a.cpu; w++) {
            for (uint64_t m = read[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                for (uint32_t i = 0; i < kBlock; i += 4) {
                    uint32_t v = Be32(be + at + i);
                    std::memcpy(a.cpu + at + i, &v, 4);
                }
                std::memcpy(L().const_last[side] + at, be + at, kBlock);
            }
        }
        held[0] = read[0];
        held[1] = read[1];
        L().const_offset[side] = uint32_t(a.offset);
        L().const_valid[side] = true;
        L().const_epoch[side] = L().const_epoch_now;
    }
    L().offsets[slot] = L().const_offset[side];
}

// big endian from the title's banks; blend: RB_BLENDCONTROL
void VulkanBackend::BindConstants(const State& s, DrawConstants& c, const Target* rt, uint32_t blend) {
    static const uint64_t kNone[2] = {};
    const uint8_t* floats = hooks_ ? hooked_constants_.Edit(*hooks_, s, c, rt, blend) : s.consts;
    Lane& l = L();
    bool lane = t_lane_ != nullptr;
    for (uint32_t side = 0; side < 2; side++) {
        const uint64_t(&read)[2] = side == 0 ? s.vs->info.constants : (s.ps ? s.ps->info.constants : kNone);
        Lane::SharedConsts& sc = l.shared_consts[side];
        bool held = lane && s.consts && s.consts == sc.consts && !(read[0] & ~sc.read[0]) && !(read[1] & ~sc.read[1]) &&
                    l.const_valid[side] && l.const_epoch[side] == l.const_epoch_now;
        if (held) {
            l.offsets[side == 0 ? kCbFloats : kCbPsFloats] = l.const_offset[side];
            continue;
        }
        BindFloats(side == 0 ? ShaderStage::Vertex : ShaderStage::Pixel, floats + side * kConstBytes, read);
        sc = {lane ? s.consts : nullptr, {read[0], read[1]}};
    }
    const Held& flow_held = l.held[kCbFlow];
    if (lane && s.bools == l.shared_bools && s.loops == l.shared_loops && l.shared_bools &&
        flow_held.epoch == l.const_epoch_now) {
        l.offsets[kCbFlow] = flow_held.offset;
    } else {
        uint32_t flow[sizeof(FlowConstants) / 4];
        for (uint32_t i = 0; i < 8; i++) flow[i] = Be32(s.bools + i * 4);
        for (uint32_t i = 0; i < 32; i++) flow[8 + i] = Be32(s.loops + i * 4);
        BindBuffer(kCbFlow, flow, sizeof(flow));
        l.shared_bools = lane ? s.bools : nullptr;
        l.shared_loops = lane ? s.loops : nullptr;
    }
    BindBuffer(kCbDraw, &c, sizeof(c));
}

bool VulkanBackend::DirectStreams(const DrawArgs& a, const ShaderInfo& vs) {
    if (!guest_buf_ || !a.fenced || !a.streams || vs.fetches.empty()) return false;
    const uint8_t* base = mem::Base();
    bool all = true;
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        uint64_t va = uint64_t(sf.data - base);
        if (!sf.data || sf.data < base || va < mem::kPhysical64k || va >= (1ull << 32) || sf.size <= sf.first) {
            return false;
        }
        uint32_t pa = mem::PhysicalFromVirtual(uint32_t(va));
        uint32_t bytes = sf.size - sf.first;
        if (uint64_t(pa) + bytes > mem::kPhysicalSize) return false;
        DirectStream& d = L().direct_streams[sf.data];
        if (d.pa != pa || d.bytes != bytes) d = {pa, bytes};
        if (d.watched && mem::Writes() != d.writes_seen) {
            if (mem::WriteSum(pa, bytes) != d.write_sum) {
                d.watched = false;
                d.rewrites++;
            } else {
                d.writes_seen = mem::Writes();
            }
        }
        if (!d.watched) {
            all = false;
            d.writes_seen = mem::Writes();
            d.write_sum = mem::WriteSum(pa, bytes);
            if (d.rewrites >= kDirectRewrites || d.write_sum > (bytes / mem::kPage + 1) * kPageRewrites) continue;
            if (!mem::Watch(pa, bytes)) {
                d.rewrites = kDirectRewrites;
                continue;
            }
            d.watched = true;
            d.since = frame_;
            continue;
        }
        all = all && frame_ >= d.since + kDirectFrames;
    }
    return all;
}

VkDescriptorSet VulkanBackend::DrawSet() {
    VkBuffer consts = ConstRing().chunks[ConstRing().at].buffer;
    bool still = L().still.vertices;
    if (still && L().still_set && L().still_set_consts == consts) return L().still_set;
    VkBuffer data = still ? still_buffer_.buffer : L().direct ? guest_buf_ : DataRing().chunks[DataRing().at].buffer;
    if (L().direct && L().guest_set && L().guest_set_consts == consts) return L().guest_set;
    if (!still && !L().direct && L().draw_set && L().draw_set_buffers[0] == consts && L().draw_set_buffers[1] == data) {
        return L().draw_set;
    }
    VkDescriptorSet set = NewSet(draw_layouts_[0]);
    if (!set) return VK_NULL_HANDLE;
    VkDescriptorBufferInfo buffers[kDrawBuffers];
    for (uint32_t i = 0; i < kDrawBuffers; i++) buffers[i] = {consts, 0, kCbRange[i]};
    VkDescriptorBufferInfo vertices{data, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[2] = {};
    for (VkWriteDescriptorSet& x : w) {
        x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        x.dstSet = set;
    }
    w[0].dstBinding = 0;
    w[0].descriptorCount = kDrawBuffers;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    w[0].pBufferInfo = buffers;
    w[1].dstBinding = kSpirvVertexBinding;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &vertices;
    vkUpdateDescriptorSets(device_, 2, w, 0, nullptr);
    if (still) {
        L().still_set = set;
        L().still_set_consts = consts;
        return set;
    }
    if (L().direct) {
        L().guest_set = set;
        L().guest_set_consts = consts;
        return set;
    }
    L().draw_set = set;
    L().draw_set_buffers[0] = consts;
    L().draw_set_buffers[1] = data;
    return set;
}

void VulkanBackend::SetDynamicState(const State& s, const StateKey& k, uint32_t stencil_ref, const Bound& b,
                                    VkPrimitiveTopology topo) {
    VkCommandBuffer cmd = Cmd();
    float view[4] = {0, 0, std::ceil(b.w * b.scale), std::ceil(b.h * b.scale)};
    RECT sr = HostRect(GuestScissor(s, b.w, b.h), b.scale);
    if (hooks_) hooks_->Viewport(s, b.rt ? *b.rt : *b.ds, view, sr);
    VkViewport vp{view[0], view[1] + view[3], view[2], -view[3], 0, 1};
    if (Latch(L().binds.viewport, vp)) vkCmdSetViewport(cmd, 0, 1, &vp);
    VkRect2D sc = Rect2D(sr);
    if (Latch(L().binds.scissor, sc)) vkCmdSetScissor(cmd, 0, 1, &sc);
    float factor[4];
    for (uint32_t i = 0; i < 4; i++) factor[i] = s.RegF(kRbBlendRed + i);
    if (Latch(L().binds.blend_factor, factor)) vkCmdSetBlendConstants(cmd, factor);
    uint32_t c = k.depth_control;
    uint32_t stencil[3] = {stencil_ref, Bits(k.stencil, 0, 8), Bits(k.stencil, 8, 8)};
    if (Latch(L().binds.stencil, stencil)) {
        vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[0]);
        vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[1]);
        vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[2]);
    }
    uint32_t depth[4] = {Bits(c, 1, 1), Bits(c, 2, 1), uint32_t(DepthCompare(Bits(c, 4, 3))), Bits(c, 0, 1)};
    if (Latch(L().binds.depth, depth)) {
        vkCmdSetDepthTestEnable(cmd, depth[0]);
        vkCmdSetDepthWriteEnable(cmd, depth[1]);
        vkCmdSetDepthCompareOp(cmd, VkCompareOp(depth[2]));
        vkCmdSetStencilTestEnable(cmd, depth[3]);
    }
    for (uint32_t face = 0; face < 2; face++) {
        uint32_t at = face == 1 && Bits(c, 7, 1) ? 20 : 8;
        uint32_t ops[4] = {Bits(c, at + 3, 3), Bits(c, at + 6, 3), Bits(c, at + 9, 3), Bits(c, at, 3)};
        if (!Latch(L().binds.stencil_ops[face], ops)) continue;
        VkStencilFaceFlags which = face == 0 ? VK_STENCIL_FACE_FRONT_BIT : VK_STENCIL_FACE_BACK_BIT;
        vkCmdSetStencilOp(cmd, which, StencilOp(ops[0]), StencilOp(ops[1]), StencilOp(ops[2]), Compare(ops[3]));
    }
    uint32_t m = k.su_mode;
    VkCullModeFlags cull = Bits(m, 0, 1) ? VK_CULL_MODE_FRONT_BIT : (Bits(m, 1, 1) ? VK_CULL_MODE_BACK_BIT : 0);
    // y flipped keeps counterclockwise fronts
    VkFrontFace front = Bits(m, 2, 1) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    uint32_t raster[2] = {uint32_t(cull), uint32_t(front)};
    if (Latch(L().binds.raster, raster)) {
        vkCmdSetCullMode(cmd, cull);
        vkCmdSetFrontFace(cmd, front);
    }
    // 24-bit depth units, negated for reversed depth
    bool biased = Bits(m, 11, 2);
    float constant = biased ? -k.poly_offset[1] * 16777216.0f : 0;
    float slope = !biased ? 0 : g_title_depth ? k.poly_offset[0] : -k.poly_offset[0];
    float bias[3] = {biased ? 1.0f : 0.0f, constant, slope};
    if (Latch(L().binds.bias, bias)) {
        vkCmdSetDepthBiasEnable(cmd, biased);
        vkCmdSetDepthBias(cmd, bias[1], 0, bias[2]);
    }
    bool strip = topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    uint32_t topology[2] = {uint32_t(topo), uint32_t(strip)};
    if (Latch(L().binds.topology, topology)) {
        vkCmdSetPrimitiveTopology(cmd, topo);
        vkCmdSetPrimitiveRestartEnable(cmd, strip);
    }
}

void VulkanBackend::Unbind() { L().binds = {}; }

VkPrimitiveTopology TopologyClass(VkPrimitiveTopology t) {
    if (t == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) return t;
    if (t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST || t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP) {
        return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    }
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

// Batches as D3D12: render thread prepares, lanes record

thread_local VulkanBackend::Lane* VulkanBackend::t_lane_ = nullptr;

void VulkanBackend::Prepare(const State& s, PreparedDraw& p) {
    p.ok = false;
    if (!s.vs || !s.consts || !s.fetch) return;
    static const ShaderInfo kNoPixelShader;
    bool same = s.fetch == prepared_fetch_ && s.vs == prepared_vs_ && s.ps == prepared_ps_;
    if (!same) {
        PrepareTextures(s, s.vs->info, 0, kVsTextures);
        if (s.ps) PrepareTextures(s, s.ps->info, 1, kPsTextures);
        prepared_fetch_ = s.fetch;
        prepared_vs_ = s.vs;
        prepared_ps_ = s.ps;
    }
    constexpr uint32_t kTargetInfos = 6;
    std::array<uint32_t, 11> regs;
    for (uint32_t i = 0; i < kTargetInfos; i++) regs[i] = s.Reg(kRbSurfaceInfo + i);
    regs[6] = s.Reg(kPaScWindowScissorBr);
    regs[7] = s.Reg(kRbColorMask);
    regs[8] = s.Reg(kRbDepthControl);
    regs[9] = s.ps ? s.ps->info.exports : 0;
    regs[10] = std::bit_cast<uint32_t>(scale_);
    if (!targets_prepared_ || regs != prepared_regs_) {
        prepared_last_ = {};
        prepared_last_.ok = FindTargets(s, s.ps ? s.ps->info : kNoPixelShader, prepared_last_.bound,
                                        prepared_last_.targets);
        prepared_regs_ = regs;
        targets_prepared_ = true;
    }
    p = prepared_last_;
}

void VulkanBackend::FetchOptions(const State& s, const ShaderInfo& info, uint32_t side, ShaderOptions& o) {
    Lane::FetchOpts& c = L().fetch_opts[side];
    uint32_t n = std::min<uint32_t>(uint32_t(info.textures.size()), 32);
    uint32_t fetch[32][6];
    for (uint32_t i = 0; i < n; i++) ReadFetch(s, info.textures[i].fetch, fetch[i]);
    if (c.info != &info || std::memcmp(c.fetch, fetch, n * sizeof(fetch[0])) != 0) {
        c.info = &info;
        std::memcpy(c.fetch, fetch, n * sizeof(fetch[0]));
        std::fill(std::begin(c.flat), std::end(c.flat), false);
        std::fill(std::begin(c.deep), std::end(c.deep), false);
        std::fill(std::begin(c.exp_adjust), std::end(c.exp_adjust), int8_t(0));
        std::fill(std::begin(c.exp_mask), std::end(c.exp_mask), uint8_t(0));
        std::fill(std::begin(c.gamma), std::end(c.gamma), uint8_t(0));
        FlatFetches(s, info, c.flat, c.deep, c.gamma);
        ExpAdjusts(s, info, c.exp_adjust, c.exp_mask);
    }
    std::copy(std::begin(c.flat), std::end(c.flat), o.flat);
    std::copy(std::begin(c.deep), std::end(c.deep), o.deep);
    std::copy(std::begin(c.exp_adjust), std::end(c.exp_adjust), o.exp_adjust);
    std::copy(std::begin(c.exp_mask), std::end(c.exp_mask), o.exp_mask);
    std::copy(std::begin(c.gamma), std::end(c.gamma), o.gamma);
}

void VulkanBackend::PrepareTextures(const State& s, const ShaderInfo& info, uint32_t side, uint32_t slots) {
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    for (uint32_t i = 0; i < used; i++) {
        const TextureBinding& b = info.textures[i];
        uint32_t fetch[6];
        ReadFetch(s, b.fetch, fetch);
        PreparedSlot& p = prepared_slots_[side][i];
        if (p.binding == &b && std::memcmp(p.fetch, fetch, sizeof(fetch)) == 0) continue;
        TextureView(b, fetch, side ? ShaderStage::Pixel : ShaderStage::Vertex, i);
        Sampler(b, fetch);
        p.binding = &b;
        std::copy(fetch, fetch + 6, p.fetch);
    }
}

void VulkanBackend::RecordLane(Lane& lane, size_t first, size_t end, const DrawFinish& finish) {
    t_lane_ = &lane;
    LaneFrame& lf = lane.frames[frame_ % kFrames];
    lane.cmd = NextBuffer(lf.pool, lf.buffers, lf.used);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(lane.cmd, &bi);
    lane.binds = {};
    for (auto& set : lane.shared_sets) set = {};
    for (auto& c : lane.shared_consts) c = {};
    lane.shared_bools = lane.shared_loops = nullptr;
    lane.attachments_written = true;
    for (size_t i = first; i < end; i++) {
        lane.at = i;
        if (finish) finish(i);
        lane.still = batch_still_[i];
        Draw(*batch_[i].first, *batch_[i].second);
    }
    EndRendering();
    vkEndCommandBuffer(lane.cmd);
    t_lane_ = nullptr;
}

void VulkanBackend::DrawBatch(size_t count, const DrawSource& get, const DrawFinish& finish) {
    size_t lanes = std::min<size_t>(kLanes - 1, count / kLaneDraws);
    if (size_t threads = lane_pool_.Threads(); lanes > threads) lanes -= lanes % threads;
    if (lanes < 2 || !BatchesDraws() || lost_.load(std::memory_order_relaxed)) {
        Backend::DrawBatch(count, get, finish);
        return;
    }
    static bool logged = false;
    if (!std::exchange(logged, true)) LOGR("Vulkan: draws recorded on up to %zu lanes", lanes_.size());
    batch_.resize(count);
    prepared_.resize(count);
    targets_prepared_ = false;
    prepared_fetch_ = nullptr;
    for (auto& side : prepared_slots_) std::fill(std::begin(side), std::end(side), PreparedSlot{});
    for (size_t i = 0; i < count; i++) {
        get(i, batch_[i].first, batch_[i].second);
        Prepare(*batch_[i].first, prepared_[i]);
    }
    for (PreparedDraw& p : prepared_) {
        if (!p.ok) continue;
        for (Image* c : p.targets.colors) {
            if (c) Transition(*c, kAttachment);
        }
        if (p.targets.depth) Transition(*p.targets.depth, kAttachment);
    }
    EndRendering();
    batch_still_.resize(count);
    for (size_t i = 0; i < count; i++) {
        if (i + 8 < count) PrefetchDraw(batch_[i + 8].second);
        if (i + 4 < count) PrefetchDraw(batch_[i + 4].second->streams);
        const State& s = *batch_[i].first;
        batch_still_[i] = s.vs ? PlaceStill(*batch_[i].second, s.vs->info) : StillDraw{};
    }
    lane_pool_.Run(lanes, [&](size_t i) {
        RecordLane(*lanes_[i], i * count / lanes, (i + 1) * count / lanes, finish);
    });
    Frame& f = CurrentFrame();
    vkEndCommandBuffer(f.cmd);
    f.chain.push_back(f.cmd);
    for (size_t i = 0; i < lanes; i++) f.chain.push_back(lanes_[i]->cmd);
    f.cmd = NextBuffer(f.pool, f.buffers, f.used);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(f.cmd, &bi);
    render_lane_.attachments_written = true;
    Unbind();
}

void VulkanBackend::Draw(const State& s, const DrawArgs& given) {
    auto skip = [&](const char* why) {
        if (cap_) CapSkip(cap_, cap_i_++, s, given, why);
    };
    if (!s.vs || !s.consts || !s.fetch) return skip("no shader or constants");
    if (!given.count) return skip("no vertices");
    if (Bits(s.Reg(kPaSuScModeCntl), 0, 2) == 3) return skip("both faces culled");
    DrawEnd draw_end{hooks_};
    DrawArgs edited;
    if (hooks_) {
        hooks_->BeginDraw(s);
        edited = given;
        if (!hooks_->Geometry(s, edited)) return skip("the game's hooks");
    }
    const DrawArgs& a = hooks_ ? edited : given;
    ShaderOptions vs_opt;
    std::copy(std::begin(s.link.export_map), std::end(s.link.export_map), vs_opt.export_map);
    ShaderOptions ps_opt;
    ps_opt.vpos_reg = s.link.vpos_reg;
    ps_opt.barycentrics = barycentrics_;
    ps_opt.alpha_test = Bits(s.Reg(kRbColorControl), 3, 1) && Bits(s.Reg(kRbColorControl), 0, 3) != 7;
    FetchOptions(s, s.vs->info, 0, vs_opt);
    if (s.ps) FetchOptions(s, s.ps->info, 1, ps_opt);
    if (hooks_) {
        PickVariants(s, vs_opt, ps_opt);
        TexFlags(s, s.vs->info, ShaderStage::Vertex, vs_opt.tex_flags);
        if (s.ps) TexFlags(s, s.ps->info, ShaderStage::Pixel, ps_opt.tex_flags);
    }
    RuntimeOptions runtime;
    runtime.Take(vs_opt, s.ps ? &ps_opt : nullptr);
    Variant* vs = EnsureVariant(s.vs, vs_opt);
    // depth only draw
    Variant* ps = s.ps ? EnsureVariant(s.ps, ps_opt) : nullptr;
    if (!vs || (s.ps && !ps)) return skip("shader still building or failed");
    if (!vs->info.fetches.empty() && !a.streams) return skip("no vertex streams");
    static const ShaderInfo kNoPixelShader;
    const ShaderInfo& ps_info = ps ? ps->info : kNoPixelShader;
    bool exporting = vs->info.memexport || ps_info.memexport;
    VkDescriptorSet exports = exporting ? ExportSet(s) : VK_NULL_HANDLE;
    if (exporting && !exports) return skip("no memory export stream");

    ReserveData(std::min<VkDeviceSize>(kDrawData, DataRing().size / 2));
    Take(ConstRing(), 0, 1, kDrawConsts);
    if (a.fences != L().draw_fences) {
        L().draw_fences = a.fences;
        L().upload_epoch++;
    }
    VkPrimitiveTopology topo;
    uint32_t count = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    if (!t_lane_) L().still = PlaceStill(a, s.vs->info);
    L().direct = !L().still.vertices && DirectStreams(a, vs->info);
    for (uint32_t tries = 0;; tries++) {
        size_t chunk = DataRing().at;
        if (!UploadIndices(a, topo, count, min, max)) return skip("no indices");
        UploadStreams(a, vs->info, min, max);
        if (tries || DataRing().at == chunk) break;
    }
    // textures first: their barriers end the render pass
    VkDescriptorSet vs_set = BindTextures(s, vs->info, ShaderStage::Vertex, kVsTextures);
    VkDescriptorSet ps_set = BindTextures(s, ps_info, ShaderStage::Pixel, kPsTextures);
    StateKey k;
    Bound bound;
    if (!vs_set || !ps_set) return skip("no descriptor sets");
    if (!BindTargets(s, ps_info, bound)) return skip("no target written");
    if (hooks_ && hooks_->Bound(*this, s, TargetsOf(bound))) {
        // all in one chunk, the passes may have filled the last
        Take(ConstRing(), 0, 1, kDrawConsts);
        std::vector<uint8_t> fetches = L().held[kCbFetch].bytes;
        BindBuffer(kCbFetch, fetches.data(), uint32_t(fetches.size()));
        vs_set = BindTextures(s, vs->info, ShaderStage::Vertex, kVsTextures);
        ps_set = BindTextures(s, ps_info, ShaderStage::Pixel, kPsTextures);
        if (!vs_set || !ps_set || !BindTargets(s, ps_info, bound)) return skip("no target written");
    }
    if (cap_ && bound.rt && CapStep(bound.rt)) {
        vs_set = BindTextures(s, vs->info, ShaderStage::Vertex, kVsTextures);
        ps_set = BindTextures(s, ps_info, ShaderStage::Pixel, kPsTextures);
        BindTargets(s, ps_info, bound);
    }
    FillKeyStates(s, bound.scale, k);
    // a point and a rectangle face either way
    if (a.prim == kPrimPointList || a.both_faces) k.su_mode &= ~3u;
    if (!bound.ds) k.depth_control = 0;
    uint32_t stencil_ref = Bits(s.Reg(kRbStencilRefMask), 0, 8);
    if (hooks_) EditStates(*hooks_, s, k, stencil_ref);
    DrawConstants c{};
    FillDrawConstants(s, bound.w, bound.h, bound.scale, c);
    c.runtime = runtime;
    c.base_vertex = a.base_vertex;
    if (a.prim == kPrimPointList) FillPointConstants(s, c);
    c.resolved_ps = L().draw_resolves[1].slots;
    c.resolve_shift = L().draw_resolves[1].shift;
    c.point_ps = L().draw_resolves[1].point;
    c.depth_ps = L().draw_resolves[1].depth;
    c.copies_ps = L().draw_resolves[1].copies;
    BindConstants(s, c, bound.rt, k.blend[0]);
    VkDescriptorSet draw_set = DrawSet();
    if (!draw_set) return skip("no descriptor sets");

    PipelineKey pk;
    pk.vs = vs->key;
    pk.ps = ps ? ps->key : 0;
    std::copy(std::begin(k.blend), std::end(k.blend), pk.blend);
    pk.color_mask = k.color_mask;
    pk.alpha_to_coverage = Bits(k.color_control, 4, 1);
    std::copy(std::begin(bound.colors), std::end(bound.colors), pk.colors);
    pk.depth = bound.ds ? kDepthFormat : VK_FORMAT_UNDEFINED;
    pk.samples = bound.samples;
    pk.topology = uint32_t(TopologyClass(topo));
    pk.wireframe = wireframe_ && Bits(k.su_mode, 3, 2) && Bits(k.su_mode, 5, 3) == 1;
    bool strip = topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    bool strip_cut = strip && Bits(s.Reg(kPaSuScModeCntl), 21, 1);
    VkPipeline pipeline = EnsurePipeline(pk, {&s, &k, &bound, strip_cut}, *vs, ps);
    if (!pipeline) return skip("pipeline still building or failed");
    g_perf.draws++;

    VkCommandBuffer cmd = Cmd();
    if (Latch(L().binds.pipeline, pipeline)) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    SetDynamicState(s, k, stencil_ref, bound, topo);
    VkDescriptorSet sets[3] = {draw_set, vs_set, ps_set};
    bool sets_changed = Latch(L().binds.sets, sets);
    if (Latch(L().binds.offsets, L().offsets) || sets_changed) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_layout_, 0, 3, sets, kDrawBuffers,
                                L().offsets);
    }
    if (exports) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_layout_, 3, 1, &exports, 0, nullptr);
    }
    uint32_t bounded = depth_bounds_ && bound.ds && !hooks_ && IsVolume(s, a) && CutVolume(s, a, presents_, L().cut);
    if (bounded) {
        Alloc ib = Take(DataRing(), count * 4, 4);
        bounded = ib.cpu != nullptr;
        if (bounded) {
            WriteIndices(L().cut, reinterpret_cast<uint32_t*>(ib.cpu));
            L().index_buffer = ib.buffer;
            L().index_offset = ib.offset;
        }
    }
    if (depth_bounds_ && Latch(L().binds.bounded, bounded)) vkCmdSetDepthBoundsTestEnable(cmd, bounded);
    bool buffer_changed = Latch(L().binds.index_buffer, L().index_buffer);
    if (Latch(L().binds.index_offset, L().index_offset) || buffer_changed) {
        vkCmdBindIndexBuffer(cmd, L().index_buffer, L().index_offset, VK_INDEX_TYPE_UINT32);
    }
    uint32_t query = BeginCountedDraw(bound.ds ? *bound.ds : *bound.rt);
    if (bounded) {
        for (const VolumePart& p : L().cut.parts) {
            vkCmdSetDepthBounds(cmd, p.near_z, p.far_z);
            vkCmdDrawIndexed(cmd, p.count, 1, p.first, 0, 0);
        }
    } else {
        vkCmdDrawIndexed(cmd, count, 1, 0, 0, 0);
    }
    EndCountedDraw(query);
    if (cap_ && query != UINT32_MAX) cap_counted_.emplace_back(cap_i_, query);
    L().binds.valid = true;
    if (cap_) {
        uint32_t rt = bound.rt ? bound.rt->surface.base : 0;
        uint32_t ds = bound.ds ? bound.ds->surface.base : 0;
        std::fprintf(cap_, "%04u draw prim %u count %u into %ux%u rt %u ds %u vs %p ps %p\n", cap_i_++, a.prim,
                     count, bound.w, bound.h, rt, ds, static_cast<const void*>(vs), static_cast<const void*>(ps));
        CapState(cap_, s);
        CapCode(cap_, cap_dir_, "vs", *s.vs);
        if (s.ps) CapCode(cap_, cap_dir_, "ps", *s.ps);
        CapShader(s.vs, vs_opt, vs);
        if (s.ps) CapShader(s.ps, ps_opt, ps);
        CapConstants(cap_, "vs", s.consts, vs->info);
        CapConstants(cap_, "ps", s.consts + kConstBytes, ps_info);
        CapStreams(cap_, a, vs->info, min, max);
        for (uint32_t i = 0; i < ps_info.textures.size(); i++) {
            uint32_t fetch[6];
            ReadFetch(s, ps_info.textures[i].fetch, fetch);
            xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
            bool resolve = FindResolved(t, ps_info.textures[i], ShaderStage::Pixel, i) != nullptr;
            std::fprintf(cap_, "     tex %u at %08X format %u %ux%u%s\n", i, t.base, uint32_t(t.format), t.width,
                         t.height, resolve ? " resolve" : "");
            CapFetch(cap_, fetch, t);
            if (!resolve) CapTexture(cap_dir_, t);
        }
        for (uint32_t i = 0; i < vs->info.textures.size(); i++) {
            uint32_t fetch[6];
            ReadFetch(s, vs->info.textures[i].fetch, fetch);
            xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
            bool resolve = FindResolved(t, vs->info.textures[i], ShaderStage::Vertex, i) != nullptr;
            std::fprintf(cap_, "     vtex %u fetch %u at %08X format %u %ux%u%s\n", i, vs->info.textures[i].fetch,
                         t.base, uint32_t(t.format), t.width, t.height, resolve ? " resolve" : "");
            CapFetch(cap_, fetch, t);
            if (!resolve) CapTexture(cap_dir_, t);
        }
    }
    if (!hooks_) return;
    last_draw_ = {&s, &pk, vs, &ps_opt, bound.rt ? bound.rt : bound.ds, count};
    hooks_->Drawn(*this, s);
    last_draw_ = {};
}

// null for a draw without a stream
VkDescriptorSet VulkanBackend::ExportSet(const State& s) {
    ExportStream e = FindExportStream(s);
    if (!e.count) return VK_NULL_HANDLE;
    std::lock_guard lock(exports_lock_);
    Exports& x = exports_[e.base];
    if (x.buffer.size < e.Bytes()) {
        Retire(x.buffer);
        VkDeviceSize size = std::max<VkDeviceSize>(std::bit_ceil(e.Bytes()), 1 << 16);
        if (!CreateBuffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostRead, x.buffer)) {
            LOGE("Vulkan: no buffer for %u memory exports", e.count);
            return VK_NULL_HANDLE;
        }
        std::memset(x.buffer.mem.map, kExportUnwritten, size_t(size));
    }
    VkDescriptorSet set = NewSet(draw_layouts_[3]);
    if (!set) return VK_NULL_HANDLE;
    VkDescriptorBufferInfo info{x.buffer.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(device_, 1, &w, 0, nullptr);
    x.stream = e;
    x.pending = true;
    return set;
}

void VulkanBackend::ReadExports(uint32_t) {
    HostBarrier();
    Submit(true);
    Begin();
    for (auto& [base, x] : exports_) {
        if (!x.pending) continue;
        uint32_t written = PackExports(x.stream, x.buffer.mem.map);
        if (cap_) CapExports(cap_, cap_i_++, x.stream, written);
        std::memset(x.buffer.mem.map, kExportUnwritten, x.stream.Bytes());
        x.pending = false;
    }
}

// whole clears also clear targets in the same EDRAM range
void VulkanBackend::Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
                          const Rect* rect) {
    g_perf.clears++;
    uint32_t height = TargetHeight(s);
    uint32_t width = TargetWidth(s);
    Rect r = GuestScissor(s, width, height);
    if (hooks_) rect = hooks_->Clear(s, rect);
    if (rect) {
        r = {std::max(r.x1, rect->x1), std::max(r.y1, rect->y1), std::min(r.x2, rect->x2), std::min(r.y2, rect->y2)};
    }
    if (r.x1 >= r.x2 || r.y1 >= r.y2) return;
    bool whole = r.x1 == 0 && r.y1 == 0 && r.x2 == int32_t(width) && r.y2 == int32_t(height);
    if (cap_) {
        std::fprintf(cap_, "%04u clear flags %X colour %g %g %g %g z %g stencil %u rect %d %d %d %d\n", cap_i_++, flags,
                     color[0], color[1], color[2], color[3], z, stencil, r.x1, r.y1, r.x2, r.y2);
        CapState(cap_, s);
    }
    auto clear = [&](Target* t, uint32_t which) {
        if (!t) return;
        if (cap_ && !t->depth) CapStep(t);
        RECT host = HostRect(r, t->scale);
        ClearTarget(*t, which, color, z, uint8_t(stencil), whole ? nullptr : &host);
        if (whole) ClearSpan(*t, which, color, z, uint8_t(stencil));
    };
    for (uint32_t i = 0; i < 4; i++) {
        if (flags >> i & 1) clear(ColorTarget(s, i, height), 1u << i);
    }
    if (flags & (kClearZ | kClearStencil)) clear(DepthTarget(s, height), flags & (kClearZ | kClearStencil));
}

// held on the host, read in place of guest memory
void VulkanBackend::Resolve(const State& s, const ResolveArgs& r) {
    tex_epoch_++;
    g_perf.resolves++;
    resolves_++;
    uint32_t height = std::max<uint32_t>(TargetHeight(s), uint32_t(r.rect.y2));
    Target* src = r.source < 4 ? ColorTarget(s, r.source, height) : DepthTarget(s, height);
    if (src) ApplySpanClear(*src);
    const xenos::FormatInfo& fi = xenos::Info(xenos::TexFormat(r.dst_format));
    bool copies = src && (!hooks_ || hooks_->Resolving(*this, s, *src, r));
    if (src && cap_) {
        std::fprintf(cap_, "%04u resolve %s %u to %08X format %u\n", cap_i_, src->depth ? "depth" : "colour",
                     src->surface.base, r.dst_base, r.dst_format);
        std::fprintf(cap_, "     rect %d %d %d %d at %d %d bias %d clear %X colour %g %g %g %g z %g\n", r.rect.x1,
                     r.rect.y1, r.rect.x2, r.rect.y2, r.dst_x, r.dst_y, r.exp_bias, r.clear, r.clear_color[0],
                     r.clear_color[1], r.clear_color[2], r.clear_color[3], r.clear_z);
        CapState(cap_, s);
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_resolve_%08X", cap_i_++, r.dst_base);
        CapSave(*src, name);
    }
    DXGI_FORMAT host = fi.host;
    float ints[4] = {};
    IntegerResolve(r, host, ints);
    if (src && RawResolve(s, r, src->depth, src->surface.format)) host = ColorFormat(src->surface.format);
    bool kept = fi.block == 1 && fi.convert != xenos::Convert::Unsupported && Vk(host) != VK_FORMAT_UNDEFINED;
    if (copies && kept && r.dst_level < r.dst_levels) {
        uint32_t w = std::max(r.dst_pitch, 1u);
        uint32_t h = std::max(r.dst_height, 1u);
        if (!src->depth && LookupResolve(w, h)) {
            const Edram& sf = src->surface;
            shrunk_.Lookup(TargetMapKey(sf.base, sf.format, sf.samples, false, src->width, 0));
        }
        float scale = ResolveScale(w, h, r.rect, src->depth, src->scale);
        Resolved& dst = EnsureResolved(ResolvedKey(r.dst_base, src->key), host, w, h, scale, r.dst_faces,
                                       r.dst_levels);
        dst.copied = -1;
        dst.guest_bytes = w * h * fi.bytes * r.dst_faces;
        dst.written = resolves_;
        dst.used = presents_;
        dst.half_centres = Bits(s.Reg(kPaSuVtxCntl), 0, 1);
        // own submit, else the bloom turns black
        if (dst.img.image && dst.img.layout == kReadOnly) {
            Submit(false);
            Begin();
        }
        if (dst.img.image) CopyResolve(*src, dst, r);
        if (dst.img.image && hooks_) hooks_->Resolved(*this, s, *src, r);
        auto read = cpu_reads_.find(r.dst_base);
        if (read != cpu_reads_.end()) ReadBackResolve(read->second, dst);
    } else if (copies) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("Vulkan: resolve to format %u left out", r.dst_format);
    }
    // only the copied rect is cleared (tile by tile resolves)
    if (src && r.clear) {
        const Rect& c = r.rect;
        bool whole = c.x1 <= 0 && c.y1 <= 0 && c.x2 >= int32_t(TargetWidth(s)) && c.y2 >= int32_t(height);
        RECT host = HostRect(c, src->scale);
        uint8_t stencil = uint8_t(r.clear_stencil);
        ClearTarget(*src, r.clear, r.clear_color, r.clear_z, stencil, whole ? nullptr : &host);
        if (whole) ClearSpan(*src, r.clear, r.clear_color, r.clear_z, stencil);
    }
}

bool Fits(const Resolved& r, DXGI_FORMAT format, uint32_t w, uint32_t h, uint32_t faces, uint32_t levels, float scale) {
    return r.img.image && r.format == format && r.width == w && r.height == h && r.faces == faces &&
           r.levels == levels && r.scale == scale;
}

Resolved& VulkanBackend::EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                                        uint32_t faces, uint32_t levels) {
    constexpr size_t kSpares = 16;  // a downsample chain resolving each of its sizes to one address
    scale = EdgeScale(scale, w, h);
    Resolved& dst = resolved_[key];
    if (Fits(dst, format, w, h, faces, levels, scale)) return dst;
    for (auto it = spare_resolved_.find(key); it != spare_resolved_.end() && it->first == key;) {
        auto next = std::next(it);
        if (it->second.scale != scale && it->second.scale != scale_ && it->second.scale != 1) {
            DropSpare(it);
        } else if (Fits(it->second, format, w, h, faces, levels, scale)) {
            std::swap(dst, it->second);
            return dst;
        }
        it = next;
    }
    if (dst.img.image) {
        if (spare_resolved_.count(key) == kSpares) DropSpare(spare_resolved_.find(key));
        spare_resolved_.emplace(key, std::move(dst));
        dst = {};
    }
    dst.format = format;
    dst.width = w;
    dst.height = h;
    dst.faces = faces;
    dst.levels = levels;
    dst.scale = scale;
    ImageDesc d;
    d.format = Vk(format);
    d.w = std::max(uint32_t(std::ceil(w * scale)), 1u);
    d.h = std::max(uint32_t(std::ceil(h * scale)), 1u);
    d.levels = levels;
    d.layers = faces;
    d.cube = faces == 6;
    d.usage = kTargetUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (!CreateImage(d, dst.img)) dst.img = {};
    return dst;
}

void VulkanBackend::DropResolvedImage(Resolved& r) { Retire(r.img); }

void VulkanBackend::DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it) {
    DropResolvedImage(it->second);
    spare_resolved_.erase(it);
}

void VulkanBackend::DropResolved(uint32_t base) {
    tex_epoch_++;
    std::erase_if(resolved_, [&](auto& entry) {
        if (uint32_t(entry.first) != base) return false;
        DropResolvedImage(entry.second);
        return true;
    });
    std::erase_if(spare_resolved_, [&](auto& entry) {
        if (uint32_t(entry.first) != base) return false;
        DropResolvedImage(entry.second);
        return true;
    });
    for (Lane* lane : {&render_lane_}) lane->stage_sets[0] = lane->stage_sets[1] = {};
    for (auto& lane : lanes_) lane->stage_sets[0] = lane->stage_sets[1] = {};
}

// long unused and lost on the console too
void VulkanBackend::ReleaseUnused() {
    auto unused = [&](uint64_t used) { return presents_ - used > kKeptUnused; };
    std::erase_if(spare_resolved_, [&](auto& entry) {
        if (!unused(entry.second.used)) return false;
        DropResolvedImage(entry.second);
        return true;
    });
    std::erase_if(resolved_, [&](auto& entry) {
        auto& [key, r] = entry;
        if (!r.img.image || !unused(r.used) || !Overwritten(resolved_, uint32_t(key), r)) return false;
        DropResolvedImage(r);
        return true;
    });
    auto tiles = [&](const Target& t) { return SpanTiles(t); };
    std::erase_if(targets_, [&](auto& entry) {
        Target& t = entry.second;
        if (!unused(t.used) || !DrawnOver(targets_, t, tiles)) return false;
        ReleasePicture(t.copy);
        ReleasePicture(t.stencil);
        span_clears_.erase(&t);
        Retire(t.img);
        return true;
    });
    ReleaseTextures(textures_, presents_, GuestBytes<Texture>, [&](Texture& t) { Retire(t.img); });
}

// D3DX copies through guest memory: kept like the resolve
void VulkanBackend::Copy(const CopyArgs& c) {
    tex_epoch_++;
    xenos::TextureFetch src = xenos::DecodeTextureFetch(c.src);
    xenos::TextureFetch dst = xenos::DecodeTextureFetch(c.dst);
    if (!dst.base) {
        LatchCpuRead(c.src);
        return;
    }
    // no source: the CPU wrote dst, guest memory holds it
    if (!src.base) {
        DropResolved(dst.base);
        cpu_reads_.erase(dst.base);
        return;
    }
    if (dst.mip_min || src.base == dst.base) return;
    std::vector<uint64_t> keys;  // the source's resolves, one per target key
    for (auto& [key, r] : resolved_) {
        if (uint32_t(key) == src.base && !src.mip_min && r.img.image) keys.push_back(key >> 32);
    }
    const xenos::FormatInfo& fi = xenos::Info(dst.format);
    if (keys.empty() || fi.convert == xenos::Convert::Unsupported) {
        DropResolved(dst.base);
        return;
    }
    // BC destination held uncompressed
    DXGI_FORMAT host = fi.block > 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : fi.host;
    if (Vk(host) == VK_FORMAT_UNDEFINED) return;
    Rect sr = c.src_rect;
    if (sr.x2 <= sr.x1 || sr.y2 <= sr.y1) sr = {0, 0, int32_t(src.width), int32_t(src.height)};
    Rect dr = c.dst_rect;
    if (dr.x2 <= dr.x1 || dr.y2 <= dr.y1) dr = {0, 0, int32_t(dst.width), int32_t(dst.height)};
    for (uint64_t key : keys) {
        Resolved& in = resolved_[ResolvedKey(src.base, key)];
        Resolved& out = EnsureResolved(ResolvedKey(dst.base, key), host, dst.width, dst.height, in.scale);
        out.copied = int32_t(dst.format);
        out.written = resolves_;
        out.used = presents_;
        if (out.img.image) CopyResolved(in, out, sr, dr);
    }
}

// as D3DX's linear and box filters
void VulkanBackend::CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst) {
    float w = float(from.width);
    float h = float(from.height);
    PassConstants c;
    float uv[4] = {src.x1 / w, src.y1 / h, (src.x2 - src.x1) / w, (src.y2 - src.y1) / h};
    std::copy(std::begin(uv), std::end(uv), c.rect);
    c.opts[1] = 1;
    c.opts[2] = 1;
    c.opts[3] = 1;
    float ts = to.scale;
    VkViewport vp{dst.x1 * ts, dst.y1 * ts, (dst.x2 - dst.x1) * ts, (dst.y2 - dst.y1) * ts, 0, 1};
    RECT sc{0, 0, LONG(to.img.w), LONG(to.img.h)};
    Transition(from.img, kReadOnly);
    VkImageView source = View(from.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle);
    RunPass(Pass::Blit, to.img, to.img.attach, to.img.format, source, c, vp, sc);
}

// lock: resolves read back from now on
void VulkanBackend::LatchCpuRead(const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool held_as_is = fi.convert == xenos::Convert::None || fi.convert == xenos::Convert::kDepth24Float;
    bool same_bytes = fi.block == 1 && held_as_is && fi.host_bytes == fi.bytes;
    if (!t.base || t.mip_min || t.dimension != xenos::Dimension::D2 || !same_bytes) return;
    std::memcpy(cpu_reads_[t.base].fetch, fetch, sizeof(CpuRead::fetch));
}

void VulkanBackend::ReadBackResolve(CpuRead& read, Resolved& from) {
    uint32_t slot = read.next;
    xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
    if (read.value[slot] || !from.img.image || from.faces != 1 || xenos::Info(t.format).host != from.format) return;
    uint32_t texel = TexelBytes(from.img.format);
    VkDeviceSize bytes = VkDeviceSize(from.img.w) * from.img.h * texel;
    Buffer& staging = read.staging[slot];
    if (staging.size < bytes) {
        Retire(staging);
        if (!CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, staging)) return;
    }
    Transition(from.img, kCopySource);
    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageExtent = {from.img.w, from.img.h, 1};
    vkCmdCopyImageToBuffer(Cmd(), from.img.image, kCopySource, staging.buffer, 1, &c);
    HostBarrier();
    // copied in the present's submit
    read.value[slot] = value_ + 1;
    read.scale[slot] = from.scale;
    read.row[slot] = from.img.w * texel;
    read.next = (slot + 1) % kReadSlots;
}

void VulkanBackend::LandCpuReads() {
    uint64_t done = Completed();
    for (auto& [base, read] : cpu_reads_) {
        xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
        for (uint32_t i = 0; i < kReadSlots; i++) {
            uint32_t slot = (read.next + i) % kReadSlots;
            if (!read.value[slot]) continue;
            if (read.value[slot] > done) break;
            read.value[slot] = 0;
            const uint8_t* p = read.staging[slot].mem.map;
            if (p) WriteTexels(p, read.row[slot], read.scale[slot], t);
        }
    }
}

void VulkanBackend::CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r) {
    bool ms = src.samples > 1;
    Pass pass = ms ? Pass::ResolveMs : Pass::Resolve;
    float ss = src.scale;
    float ds = dst.scale;
    float k = ss / ds;
    Rect span{r.dst_x, r.dst_y, r.dst_x + r.rect.x2 - r.rect.x1, r.dst_y + r.rect.y2 - r.rect.y1};
    RECT to = HostRect(span, ds);
    float bias = src.depth ? 1.0f : std::exp2(float(r.exp_bias));
    PassConstants c;
    c.rect[0] = r.rect.x1 * ss + (to.left - r.dst_x * ds) * k;
    c.rect[1] = r.rect.y1 * ss + (to.top - r.dst_y * ds) * k;
    c.rect[2] = (to.right - to.left) * k;
    c.rect[3] = (to.bottom - to.top) * k;
    c.opts[0] = float(src.samples);
    // 2 cuts depth to the 20e4 of a k_24_8_FLOAT texture
    float depth = src.depth ? 1.0f : 0.0f;
    if (src.depth && xenos::TexFormat(r.dst_format) == xenos::TexFormat::k_24_8_FLOAT) depth = 2;
    if (g_title_depth) depth = -depth;
    c.opts[1] = depth;
    c.opts[3] = bias;
    c.swizzle[0] = r.swap && !src.depth ? kRedBlueSwizzle : kIdentitySwizzle;
    DXGI_FORMAT held = DXGI_FORMAT_UNKNOWN;
    if (!src.depth) IntegerResolve(r, held, c.ints);
    VkViewport vp{float(to.left), float(to.top), float(to.right - to.left), float(to.bottom - to.top), 0, 1};
    RECT sc{0, 0, LONG(std::max(dst.img.w >> r.dst_level, 1u)), LONG(std::max(dst.img.h >> r.dst_level, 1u))};
    Transition(src.img, kReadOnly);
    uint32_t face = std::min(r.dst_face, dst.faces - 1);
    VkImageView view = AttachView(dst.img, r.dst_level, face);
    RunPass(pass, dst.img, view, dst.img.format, src.read_view, c, vp, sc, 1, r.dst_level);
}


// size or vsync changed: new swap chain once idle
bool VulkanBackend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = uint32_t(std::max<LONG>(rc.right - rc.left, 0));
    uint32_t h = uint32_t(std::max<LONG>(rc.bottom - rc.top, 0));
    if (!w || !h) return false;
    bool changed = w != swap_w_ || h != swap_h_ || app::Get().vsync != vsync_ || swap_stale_ || !swapchain_ ||
                   HdrWanted() != hdr_want_;
    if (!changed) return true;
    vkDeviceWaitIdle(device_);
    return CreateSwapChain() && swapchain_;
}

bool VulkanBackend::Acquire(uint32_t& index) {
    app::CostTimer timer(app::g_cost.gpu_wait_ns);
    VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, CurrentFrame().acquired, VK_NULL_HANDLE,
                                       &index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        swap_stale_ = true;
        return false;
    }
    if (r == VK_SUBOPTIMAL_KHR) swap_stale_ = true;
    if (r == VK_ERROR_DEVICE_LOST && !lost_.exchange(true)) LOGE("Vulkan: the GPU is lost");
    return r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR;
}

// HDR10 for SDR too, not left to the driver
bool VulkanBackend::HdrWanted() const { return hdr_.on; }

// HDR10 where the display and the surface have it, else 8 bit sRGB
void VulkanBackend::PickSwapFormat() {
    hdr_want_ = HdrWanted();
    swap_format_ = kSwapFormat;
    swap_space_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    if (!hdr_want_) return;
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, formats.data());
    for (const VkSurfaceFormatKHR& f : formats) {
        if (f.format == kHdr10Format && f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT) {
            swap_format_ = f.format;
            swap_space_ = f.colorSpace;
            return;
        }
    }
    LOGR("Display HDR: the swap chain can't show HDR10, SDR it is");
}

// HDR10's frame and overlay images at the swap chain's size
bool VulkanBackend::EnsureOutTargets() {
    if (out_[0].image && out_[1].image && out_[0].w == swap_w_ && out_[0].h == swap_h_) return true;
    const VkFormat formats[2] = {kOutFrameFormat, kSwapFormat};
    for (int i = 0; i < 2; i++) {
        if (out_[i].image) Retire(out_[i]);
        ImageDesc d{formats[i], swap_w_, swap_h_, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
        if (!CreateImage(d, out_[i])) {
            LOGE("Vulkan: no %ux%u HDR10 output image", swap_w_, swap_h_);
            return false;
        }
    }
    return true;
}

// the frame over dst at FrameAspect, bars around it
void VulkanBackend::BlitToSwap(VkImageView src, uint32_t swizzle, float w, float h, Image& dst) {
    FrameBox at = FitFrame(swap_w_, swap_h_);
    PassConstants c;
    c.rect[2] = ShownSize(w, at.w);
    c.rect[3] = ShownSize(h, at.h);
    c.opts[0] = 1;
    c.swizzle[0] = swizzle;
    FrameColour(c.mix);
    VkViewport vp{at.x, at.y, at.w, at.h, 0, 1};
    RECT sc{0, 0, LONG(swap_w_), LONG(swap_h_)};
    RunPass(Pass::ResolveFilter, dst, dst.attach, dst.format, src, c, vp, sc, 1, 0, &gamma_);
}

void VulkanBackend::ClearSwapImage(Image& bb, float alpha) {
    BeginRendering(bb, bb.attach);
    VkClearAttachment a{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
    a.clearValue.color = {{0, 0, 0, alpha}};
    VkClearRect cr{{{0, 0}, {bb.w, bb.h}}, 0, 1};
    vkCmdClearAttachments(Cmd(), 1, &a, 1, &cr);
}

void VulkanBackend::RenderUi(Image& dst) {
    std::lock_guard lock(app::UiLock());
    app::PrepareUiAtlas();
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    app::DrawAchievementPopup();
    ImGui::Render();
    BeginRendering(dst, dst.attach);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), Cmd());
    Unbind();
}

// null: nothing in place of the front buffer
const Pic* VulkanBackend::HookedFrame(const xenos::TextureFetch& t) {
    return hooks_ ? static_cast<const Pic*>(hooks_->Frame(*this, FindResolve(t.base))) : nullptr;
}

// the title's front buffer, or what is shown in its place, into dst
void VulkanBackend::DrawFront(const xenos::TextureFetch& t, const Pic* shown, Image& dst) {
    if (shown) {
        Transition(*shown->img, kReadOnly);
        BlitToSwap(shown->view, Swizzle(t), float(shown->w), float(shown->h), dst);
        return;
    }
    auto resolved = resolved_.find(ResolvedKey(t.base, 0));
    if (resolved != resolved_.end() && resolved->second.img.image) {
        Resolved& r = resolved->second;
        r.used = presents_;
        Transition(r.img, kReadOnly);
        BlitToSwap(View(r.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle), Swizzle(t),
                   r.width * r.scale, r.height * r.scale, dst);
    } else if (Texture* tex = EnsureTexture(t)) {
        BlitToSwap(View(tex->img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle), Swizzle(t),
                   float(t.width), float(t.height), dst);
    }
}

// the frame and the overlay, both drawn first, as HDR10 into bb
void VulkanBackend::EncodeHdr10(Image& bb) {
    VkPipeline pipeline = EnsurePass(Pass::Hdr10, bb.format);
    bool sdr = !app::Get().hdr_output;
    float p[8] = {hdr_.paper, sdr ? hdr_.paper : hdr_.peak, sdr ? 1.0f : 0.0f};
    Alloc cb = Take(CurrentFrame().consts, sizeof(p), ubo_align_);
    if (!pipeline || !cb.cpu) return;
    std::memcpy(cb.cpu, p, sizeof(p));
    Transition(out_[0], kReadOnly);
    Transition(out_[1], kReadOnly);
    BeginRendering(bb, bb.attach);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    SetViewport(0, 0, float(swap_w_), float(swap_h_));
    VkRect2D sc{{0, 0}, {swap_w_, swap_h_}};
    vkCmdSetScissor(Cmd(), 0, 1, &sc);
    VkDescriptorBufferInfo buffer{cb.buffer, cb.offset, sizeof(p)};
    VkDescriptorImageInfo views[2] = {{VK_NULL_HANDLE, out_[0].view, kReadOnly},
                                      {VK_NULL_HANDLE, out_[1].view, kReadOnly}};
    VkWriteDescriptorSet w[2] = {};
    for (VkWriteDescriptorSet& x : w) x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstBinding = 1;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w[0].pBufferInfo = &buffer;
    w[1].dstBinding = kSpirvPassTexture;
    w[1].descriptorCount = 2;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[1].pImageInfo = views;
    vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pass_layout_, 0, 2, w);
    vkCmdDraw(Cmd(), 4, 1, 0, 0);
    Unbind();
}

// a screenshot's copy into shot_, its bytes per texel; 0 when it failed
uint32_t VulkanBackend::CopyShot(Image& img) {
    uint32_t texel = img.format == kOutFrameFormat ? 8 : 4;
    VkDeviceSize size = VkDeviceSize(img.w) * img.h * texel;
    if (!CreateBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, shot_)) return 0;
    Transition(img, kCopySource);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {img.w, img.h, 1};
    vkCmdCopyImageToBuffer(Cmd(), img.image, kCopySource, shot_.buffer, 1, &region);
    HostBarrier();
    return texel;
}

// minimized: nothing shown
void VulkanBackend::ShowFrame(const xenos::TextureFetch& t) {
    uint32_t index = 0;
    bool shown = ResizeSwap() && Acquire(index);
    if (!shown) {
        Submit(false);
        return;
    }
    const Pic* frame = HookedFrame(t);
    Image& bb = swap_images_[index];
    bb.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    ClearSwapImage(bb);
    uint32_t shot = 0;  // bytes per texel
    if (swap_format_ == kHdr10Format && EnsureOutTargets()) {
        ClearSwapImage(out_[0]);
        ClearSwapImage(out_[1], 0);
        DrawFront(t, frame, out_[0]);
        if (g_screenshot.exchange(false)) shot = CopyShot(out_[0]);
        RenderUi(out_[1]);
        EncodeHdr10(bb);
    } else {
        DrawFront(t, frame, bb);
        if (g_screenshot.exchange(false) && swap_copies_) shot = CopyShot(bb);
        RenderUi(bb);
    }
    Transition(bb, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    Presenting p{CurrentFrame().acquired, rendered_[index]};
    Submit(false, &p);
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &p.rendered;
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &index;
    app::Pace();  // fps cap right before present
    VkResult r = vkQueuePresentKHR(queue_, &pi);
    app::Presented();
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) swap_stale_ = true;
    if (r == VK_ERROR_DEVICE_LOST && !lost_.exchange(true)) LOGE("Vulkan: present lost the GPU");
    if (shot) {
        vkQueueWaitIdle(queue_);
        SaveScreenshot(bb.w, bb.h, shot_.mem.map, size_t(bb.w) * shot, shot == 8);
        Retire(shot_);
        shot_ = {};
    }
    bool failed = r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR && r != VK_ERROR_OUT_OF_DATE_KHR;
    if (failed && !std::exchange(present_failed_, true)) LOGE("Vulkan: present failed (%d)", int(r));
}

void VulkanBackend::Present(const uint32_t front[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(front);
    if (cap_) {
        FinishCapture(t);
    } else if (g_capture.exchange(false)) {
        StartCapture();
    }
    hdr_ = UpdateHdrDisplay();
    ShowFrame(t);
    latency::Submitted(latency_fence_, value_);
    presents_++;
    frame_++;
    tex_epoch_++;
    lent_.clear();
    HashAhead();
    frame_textures_.clear();
    RecycleFrame(CurrentFrame());
    Begin();
    LandCpuReads();
    if (texturedumper::Update()) ReleasePackTextures();
    if (still_.Renew(presents_)) Retire(still_buffer_);
    if (presents_ % kKeptUnused == 0) ReleaseUnused();

    fps_frames_++;
    auto now = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(now - fps_start_).count();
    if (secs >= 0.5) {
        fps_ = fps_frames_ / secs;
        fps_frames_ = 0;
        fps_start_ = now;
    }
    if (diag::Perf()) LogPerf();
    // new pipelines reach the cache within a minute
    if (pipelines_made_ != pipelines_saved_ && now - cache_saved_ > std::chrono::seconds(60)) SavePipelineCache(false);
    if (t.height) guest_h_ = t.height;
    ApplySettings();
}

// a new MSAA waits for its pipelines
void VulkanBackend::ApplySettings() {
    float scale = std::min(app::RenderScale(guest_h_), float(max_size_) / float(std::max(guest_w_, guest_h_)));
    bool remade = false;
    if (scale != scale_) {
        DropTargets();
        scale_ = scale;
        remade = true;
        LOGR("Vulkan: render scale %.3f", scale_);
    }
    const uint32_t msaa = app::Get().msaa;
    if (msaa == msaa_set_) {
        if (ahead_) ahead_->cancel = true;
        ahead_.reset();
    } else if (!ahead_ || ahead_->msaa_set != msaa) {
        PrepareAhead(msaa);
    } else if (ahead_->done) {
        {
            std::lock_guard shared(lane_lock_);
            TakeBuilt();
        }
        DropTargets();
        msaa_set_ = msaa;
        msaa_ = ahead_->msaa;
        LOGR("Vulkan: MSAA %ux, %zu pipelines made ahead", msaa_, ahead_->making.size());
        ahead_.reset();
        remade = true;
    }
    if (!hooks_) return;
    if (hooks_->Settings()) {
        DropTargets();
        remade = true;
    }
    if (remade) ResetHooks();
}

// Render hooks

void VulkanBackend::HookCommand(const State& s, uint32_t id, const float* p, uint32_t n) {
    if (!hooks_) return;
    if (cap_) std::fprintf(cap_, "%04u hook command %u\n", cap_i_++, id);
    hooks_->Command(*this, s, id, p, n);
}

void VulkanBackend::ReleasePictures() {
    while (!pictures_.empty()) ReleasePicture(pictures_.back().get());
}

void VulkanBackend::ResetHooks() {
    ReleasePictures();
    hooks_->Reset(*this);
}

Picture* VulkanBackend::MakePicture(uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* pixels, uint32_t pitch) {
    ImageDesc d{Vk(fmt), w, h, kTargetUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    auto p = std::make_unique<Pic>();
    if (d.format == VK_FORMAT_UNDEFINED || !CreateImage(d, p->own)) return nullptr;
    p->w = w;
    p->h = h;
    p->fmt = fmt;
    p->img = &p->own;
    p->view = p->own.view;
    p->attach = p->own.attach;
    if (pixels) {
        UploadTransition(p->own, kCopyDest);
        UploadLevel(p->own, 0, 0, static_cast<const uint8_t*>(pixels), pitch, size_t(pitch) * h, 1);
        UploadTransition(p->own, kReadOnly);
    } else {
        VkClearColorValue black{};
        VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        Transition(p->own, kCopyDest);
        vkCmdClearColorImage(Cmd(), p->own.image, kCopyDest, &black, 1, &all);
    }
    pictures_.push_back(std::move(p));
    return pictures_.back().get();
}

void VulkanBackend::ReleasePicture(Picture* p) {
    auto it = std::find_if(pictures_.begin(), pictures_.end(), [&](const auto& own) { return own.get() == p; });
    if (it == pictures_.end()) return;
    Retire((*it)->own);
    for (Buffer& b : (*it)->texel) Retire(b);
    pictures_.erase(it);
}

Picture* VulkanBackend::Lend(TargetBase& base, bool stencil) {
    Target& t = static_cast<Target&>(base);
    ApplySpanClear(t);
    VkImageView view = t.img.view;
    if (stencil) view = StencilView(t.img);
    if (!t.depth) view = View(t.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle, t.attach_format);
    if (!view) return nullptr;
    Pic& p = lent_.emplace_back();
    p.w = t.w;
    p.h = t.h;
    p.fmt = t.depth ? DXGI_FORMAT_R32_FLOAT : t.fmt;
    p.img = &t.img;
    p.view = view;
    return &p;
}

Picture* VulkanBackend::FindResolve(uint32_t address, uint64_t key) {
    auto it = resolved_.find(ResolvedKey(address, key));
    if (it == resolved_.end() || !it->second.img.image || it->second.faces > 1) return nullptr;
    Resolved& r = it->second;
    r.used = presents_;
    Pic& p = lent_.emplace_back();
    p.w = r.img.w;
    p.h = r.img.h;
    p.fmt = r.format;
    p.img = &r.img;
    p.view = r.img.view;
    p.attach = r.img.attach;
    return &p;
}

bool VulkanBackend::DrawPass(const PassInfo& p, Image& dst, VkImageView view, VkFormat format) {
    constexpr uint32_t kInputs = uint32_t(std::size(PassInfo{}.in));
    VkPipeline pipeline = EnsurePassPipeline(p, format, dst.samples);
    Alloc cb = Take(CurrentFrame().consts, kPassBytes, ubo_align_);
    if (!pipeline || !cb.cpu) return false;
    if (p.bytes) std::memcpy(cb.cpu, p.constants, std::min(p.bytes, kPassBytes));
    VkDescriptorImageInfo views[kInputs];
    for (uint32_t i = 0; i < kInputs; i++) {
        const Pic* in = static_cast<const Pic*>(p.in[i]);
        if (in) Transition(*in->img, kReadOnly);
        views[i] = {VK_NULL_HANDLE, in ? in->view : dummy_[0].view, kReadOnly};
    }
    BeginRendering(dst, view);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    SetViewport(0, 0, float(dst.w), float(dst.h));
    RECT area{0, 0, LONG(dst.w), LONG(dst.h)};
    if (p.rect[2]) area = {p.rect[0], p.rect[1], p.rect[2], p.rect[3]};
    VkRect2D sc = Rect2D(area);
    vkCmdSetScissor(Cmd(), 0, 1, &sc);
    VkDescriptorBufferInfo buffer{cb.buffer, cb.offset, kPassBytes};
    VkDescriptorImageInfo samplers[2] = {{linear_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
                                         {point_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED}};
    VkWriteDescriptorSet w[3] = {};
    for (VkWriteDescriptorSet& x : w) x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstBinding = 1;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w[0].pBufferInfo = &buffer;
    w[1].dstBinding = kSpirvPassTexture;
    w[1].descriptorCount = kInputs;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[1].pImageInfo = views;
    w[2].dstBinding = kSpirvPassSampler;
    w[2].descriptorCount = 2;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[2].pImageInfo = samplers;
    vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pass_layout_, 0, 3, w);
    vkCmdDraw(Cmd(), 3, 1, 0, 0);
    Unbind();
    last_draw_ = {};
    return true;
}

bool VulkanBackend::RunPass(const PassInfo& p, Picture& out) {
    Pic& to = static_cast<Pic&>(out);
    return to.attach && DrawPass(p, *to.img, to.attach, to.img->format);
}

bool VulkanBackend::RunPass(const PassInfo& p, TargetBase& out) {
    Target& t = static_cast<Target&>(out);
    if (t.depth) return false;
    ApplySpanClear(t);
    return DrawPass(p, t.img, TargetView(t), t.attach_format);
}

std::string VulkanBackend::PixelHlsl() {
    const Shader* ps = last_draw_.state ? last_draw_.state->ps : nullptr;
    if (!ps) return {};
    ShaderInfo info;
    return TranslateShader(ShaderStage::Pixel, ps->code.data(), ps->code.size(), *last_draw_.ps_opt, info,
                           ShaderTarget::Spirv);
}

bool VulkanBackend::Redraw(const std::string& pixel_hlsl, Picture& out) {
    Pic& to = static_cast<Pic&>(out);
    const LastDraw& d = last_draw_;
    if (!d.bound || !to.attach || to.w != d.bound->w || to.h != d.bound->h) return false;
    // held: a build thread may outlive this renderer
    const Shader* owner = d.state->ps ? d.state->ps : d.state->vs;
    auto& ps = Host(owner).variants[Hash64(pixel_hlsl.data(), pixel_hlsl.size(), owner->hash)];
    if (!ps) {
        ps = std::make_unique<Variant>();
        Build(*ps, pixel_hlsl, barycentrics_ ? L"ps_6_1" : L"ps_6_0");
    }
    if (ps->building.load(std::memory_order_acquire) || ps->spirv.empty()) return false;
    PipelineKey k = *d.key;
    k.ps = ps->key;
    std::fill(std::begin(k.blend), std::end(k.blend), kNoBlend);
    k.color_mask = 0xF;
    k.alpha_to_coverage = 0;
    std::fill(std::begin(k.colors), std::end(k.colors), VK_FORMAT_UNDEFINED);
    k.colors[0] = to.img->format;
    k.depth = VK_FORMAT_UNDEFINED;
    k.samples = 1;
    VkPipeline pipeline = EnsurePipeline(k, {}, *d.vs, ps.get());
    if (!pipeline) return false;
    BeginRendering(*to.img, to.attach);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdSetDepthTestEnable(Cmd(), false);
    vkCmdSetDepthWriteEnable(Cmd(), false);
    vkCmdSetStencilTestEnable(Cmd(), false);
    vkCmdDrawIndexed(Cmd(), d.count, 1, 0, 0, 0);
    Unbind();
    return true;
}

bool VulkanBackend::ReadTexel(Picture& picture, uint32_t x, uint32_t y, void* texel) {
    Pic& p = static_cast<Pic&>(picture);
    if (!p.own.image || x >= p.w || y >= p.h) return false;
    Buffer& buffer = p.texel[p.next];
    uint64_t& value = p.value[p.next];
    if (value > Completed()) return false;
    uint32_t bytes = PictureTexelBytes(p.fmt);
    bool got = value != 0;
    if (got) std::memcpy(texel, buffer.mem.map, bytes);
    value = 0;
    if (!buffer.buffer && !CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, buffer)) return got;
    Transition(p.own, kCopySource);
    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageOffset = {int32_t(x), int32_t(y), 0};
    c.imageExtent = {1, 1, 1};
    EndRendering();
    vkCmdCopyImageToBuffer(Cmd(), p.own.image, kCopySource, buffer.buffer, 1, &c);
    HostBarrier();
    value = value_ + 1;  // the next submit's
    p.next = (p.next + 1) % kFrames;
    return got;
}

void VulkanBackend::Capture(TargetBase& t, const char* tag) {
    if (!cap_) return;
    last_draw_ = {};
    char name[48];
    std::snprintf(name, sizeof(name), "%04u_%s_%u", cap_i_++, tag, t.surface.base);
    CapSave(static_cast<Target&>(t), name);
}


void VulkanBackend::StartCapture() {
    cap_dir_ = CaptureFolder(presents_);
    std::error_code ec;
    std::filesystem::create_directories(cap_dir_, ec);
    cap_ = _wfopen((cap_dir_ / "draws.txt").c_str(), L"w");
    cap_i_ = 0;
    cap_rt_ = nullptr;
    cap_shaders_.clear();
    cap_counted_.clear();
    if (cap_) LOGR("capture: frame %llu into %ls", static_cast<unsigned long long>(presents_), cap_dir_.c_str());
}

void VulkanBackend::FinishCapture(const xenos::TextureFetch& front) {
    CapStep(nullptr);
    auto resolved = resolved_.find(ResolvedKey(front.base, 0));
    if (resolved != resolved_.end() && resolved->second.img.image) {
        Resolved& r = resolved->second;
        r.used = presents_;
        uint32_t w = uint32_t(std::ceil(r.width * r.scale));
        uint32_t h = uint32_t(std::ceil(r.height * r.scale));
        CapSave(r.img, View(r.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle), 1, false, w, h, "present");
    }
    CapCounts();
    std::fclose(cap_);
    cap_ = nullptr;
    LOGR("capture: %u steps saved", cap_i_);
}

void VulkanBackend::CapCounts() {
    if (cap_counted_.empty()) return;
    Submit(true);
    Begin();
    std::vector<std::pair<uint32_t, uint64_t>> draws;
    for (auto [step, query] : cap_counted_) {
        uint64_t passed = 0;
        VkResult r = vkGetQueryPoolResults(device_, query_pool_, query, 1, sizeof(passed), &passed, sizeof(passed),
                                           VK_QUERY_RESULT_64_BIT);
        if (r == VK_SUCCESS) draws.emplace_back(step, passed);
    }
    CapPassed(cap_, draws);
}

bool VulkanBackend::CapStep(Target* rt) {
    if (rt == cap_rt_) return false;
    Target* last = std::exchange(cap_rt_, rt);
    if (last) {
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_%u_%ux%u", cap_i_, last->surface.base, last->width, last->height);
        CapSave(*last, name);
    }
    return last != nullptr;
}

void VulkanBackend::CapSave(Target& t, const std::string& name) {
    CapSave(t.img, t.read_view, t.samples, t.depth, t.w, t.h, name);
}

// 8-bit copy as BMP; waits for the GPU
void VulkanBackend::CapSave(Image& src, VkImageView view, uint32_t samples, bool depth, uint32_t w, uint32_t h,
                            const std::string& name) {
    Pass pass = samples > 1 ? Pass::ResolveMs : Pass::Resolve;
    if (!view || !w || !h) return;
    Image copy;
    ImageDesc d{VK_FORMAT_B8G8R8A8_UNORM, w, h, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    Buffer readback;
    if (!CreateImage(d, copy)) return;
    if (!CreateBuffer(VkDeviceSize(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, readback)) {
        DestroyImage(copy);
        return;
    }
    PassConstants c;
    c.rect[2] = float(w);
    c.rect[3] = float(h);
    c.opts[0] = float(samples);
    c.opts[1] = !depth ? 0.0f : g_title_depth ? -1.0f : 1.0f;
    VkViewport vp{0, 0, float(w), float(h), 0, 1};
    RECT sc{0, 0, LONG(w), LONG(h)};
    Transition(src, kReadOnly);
    RunPass(pass, copy, copy.attach, copy.format, view, c, vp, sc);
    Transition(copy, kCopySource);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(Cmd(), copy.image, kCopySource, readback.buffer, 1, &region);
    HostBarrier();
    Submit(true);
    Begin();
    std::vector<uint8_t> px(readback.mem.map, readback.mem.map + size_t(w) * h * 4);
    WriteBmp(cap_dir_ / (name + ".bmp"), w, h, px);
    Retire(copy);
    Retire(readback);
}

void VulkanBackend::CapShader(const Shader* sh, const ShaderOptions& opt, const Variant* v) {
    if (!cap_shaders_.insert(v).second) return;
    ShaderInfo info;
    std::string hlsl = TranslateShader(sh->stage, sh->code.data(), sh->code.size(), opt, info, ShaderTarget::Spirv);
    std::filesystem::path dir = cap_dir_ / "shaders";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char name[32];
    std::snprintf(name, sizeof(name), "%p.hlsl", static_cast<const void*>(v));
    std::ofstream(dir / name, std::ios::binary) << hlsl;
}


uint32_t VulkanBackend::BeginCountedDraw(const Target& tested) {
    if ((open_queries_.empty() && !cap_) || !query_pool_) return UINT32_MAX;
    uint32_t q = query_next_;
    if (query_value_[q] > Completed()) return UINT32_MAX;
    query_next_ = (query_next_ + 1) % kQueries;
    vkCmdResetQueryPool(UploadCmd(), query_pool_, q, 1);
    query_value_[q] = value_ + 1;
    vkCmdBeginQuery(Cmd(), query_pool_, q, precise_ ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    for (uint32_t open : open_queries_) {
        title_queries_[open].draws.push_back(q);
        title_queries_[open].value = value_ + 1;
        title_queries_[open].per_title = tested.SamplesPerTitle();
    }
    return q;
}

void VulkanBackend::EndCountedDraw(uint32_t q) {
    if (q != UINT32_MAX) vkCmdEndQuery(Cmd(), query_pool_, q);
}

void VulkanBackend::BeginQuery(uint32_t q) {
    q %= kQuerySlots;
    TitleQuery& t = title_queries_[q];
    if (t.open) return;
    t.open = true;
    t.draws.clear();
    t.value = 0;
    open_queries_.push_back(q);
}

void VulkanBackend::EndQuery(uint32_t q) {
    q %= kQuerySlots;
    TitleQuery& t = title_queries_[q];
    if (!t.open) return;
    t.open = false;
    std::erase(open_queries_, q);
}

bool VulkanBackend::QueryResult(uint32_t q, uint32_t& samples) {
    q %= kQuerySlots;
    TitleQuery& t = title_queries_[q];
    if (t.open) return false;
    if (t.value > value_) {
        Submit(false);
        Begin();
    }
    if (t.value > Completed()) return false;
    uint64_t sum = 0;
    for (uint32_t d : t.draws) {
        uint64_t n = 0;
        VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT;
        if (vkGetQueryPoolResults(device_, query_pool_, d, 1, sizeof(n), &n, sizeof(n), flags) == VK_SUCCESS) sum += n;
    }
    samples = TitleSamples(sum, t.per_title);
    return true;
}

}  // namespace

std::unique_ptr<Backend> CreateVulkanBackend() { return std::make_unique<VulkanBackend>(); }

}  // namespace gpu
