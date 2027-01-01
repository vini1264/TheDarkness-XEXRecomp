#include "gpu/volumes.h"

#include <emmintrin.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <unordered_map>

#include "app/app.h"
#include "gpu/backend_common.h"

namespace gpu {

struct Volume {
    struct Piece {
        uint32_t first;  // index
        uint32_t count;
        uint32_t point;  // in fours
        uint32_t points;
        bool closed;
    };
    std::vector<uint32_t> indices;  // piece by piece
    std::vector<Piece> pieces;
    std::vector<__m128> points;  // four x, four y, four z
};

namespace {

constexpr uint32_t kLeastIndices = 256 * 3;
constexpr uint32_t kMostStream = 1 << 20;
constexpr uint32_t kParts = 32;
constexpr uint32_t kLeastPart = 32 * 3;
constexpr double kOpen = 0.002;      // of the area, more is a hole
constexpr float kDepthSlack = 1e-6f;  // rounding, the depth is a float near 1
constexpr uint64_t kKeptFrames = 1800;
constexpr uint64_t kSweepFrames = 256;

struct Kept {
    uint64_t first = 0;  // frame
    uint64_t last = 0;
    bool built = false;
    std::shared_ptr<const Volume> volume;  // null when built: nothing to cut
};

std::mutex g_lock;
std::unordered_map<uint64_t, Kept> g_kept;
uint64_t g_built = 0;  // frame
uint64_t g_swept = 0;

uint32_t Index(const DrawArgs& a, uint32_t i) {
    if (a.index32) {
        uint32_t v;
        std::memcpy(&v, a.indices + i * 4, 4);
        xenos::SwapEndian(reinterpret_cast<uint8_t*>(&v), 4, xenos::Endian(a.index_endian));
        return v;
    }
    uint16_t v;
    std::memcpy(&v, a.indices + i * 2, 2);
    return xenos::Endian(a.index_endian) == xenos::Endian::Swap8In16 ? __builtin_bswap16(v) : v;
}

// pieces share no corner; null: none is closed, or a bad index
std::shared_ptr<const Volume> Build(const DrawArgs& a) {
    const StreamFetch& sf = a.streams[0];
    uint32_t stride = sf.fetch.stride;
    struct Corner {
        uint64_t at;  // xyz packed
        uint32_t index;
    };
    std::vector<Corner> corners(a.count);
    for (uint32_t i = 0; i < a.count; i++) {
        uint32_t v = Index(a, i);
        int64_t at = (int64_t(v) + a.base_vertex) * stride + sf.fetch.address - sf.first;
        if (at < 0 || at + 8 > int64_t(sf.size) - sf.first) return nullptr;
        uint16_t p[3];
        std::memcpy(p, sf.data + at, 6);
        corners[i] = {uint64_t(__builtin_bswap16(p[0])) | uint64_t(__builtin_bswap16(p[1])) << 16 |
                          uint64_t(__builtin_bswap16(p[2])) << 32, v};
    }
    std::vector<uint64_t> points(a.count);
    for (uint32_t i = 0; i < a.count; i++) points[i] = corners[i].at;
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());

    std::vector<uint32_t> parent(points.size());
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](uint32_t p) {
        while (parent[p] != p) p = parent[p] = parent[parent[p]];
        return p;
    };
    std::vector<uint32_t> point(a.count);
    for (uint32_t i = 0; i < a.count; i++) {
        point[i] = uint32_t(std::lower_bound(points.begin(), points.end(), corners[i].at) - points.begin());
        if (i % 3) parent[root(point[i])] = root(point[i - 1]);
    }

    std::vector<uint32_t> piece(points.size(), UINT32_MAX);
    std::vector<std::vector<uint32_t>> triangles;
    for (uint32_t i = 0; i < a.count; i += 3) {
        uint32_t& p = piece[root(point[i])];
        if (p == UINT32_MAX) {
            p = uint32_t(triangles.size());
            triangles.emplace_back();
        }
        triangles[p].push_back(i);
    }

    auto volume = std::make_shared<Volume>();
    volume->indices.reserve(a.count);
    bool any = false;
    std::vector<uint32_t> held;
    for (const std::vector<uint32_t>& all : triangles) {
        Volume::Piece out{uint32_t(volume->indices.size()), uint32_t(all.size()) * 3, uint32_t(volume->points.size())};
        double sum[3] = {};
        double area = 0;
        held.clear();
        for (uint32_t t : all) {
            double p[3][3];
            for (uint32_t k = 0; k < 3; k++) {
                volume->indices.push_back(corners[t + k].index);
                held.push_back(point[t + k]);
                for (uint32_t c = 0; c < 3; c++) p[k][c] = double(corners[t + k].at >> 16 * c & 0xFFFF);
            }
            double length = 0;
            for (uint32_t c = 0; c < 3; c++) {
                uint32_t d = (c + 1) % 3;
                uint32_t e = (c + 2) % 3;
                double n = (p[1][d] - p[0][d]) * (p[2][e] - p[0][e]) - (p[1][e] - p[0][e]) * (p[2][d] - p[0][d]);
                sum[c] += n;
                length += n * n;
            }
            area += std::sqrt(length);
        }
        // the faces of a closed surface cancel out
        out.closed = std::sqrt(sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]) <= area * kOpen;
        any |= out.closed;
        std::sort(held.begin(), held.end());
        held.erase(std::unique(held.begin(), held.end()), held.end());
        for (size_t i = 0; i < held.size(); i += 4) {
            alignas(16) float xyz[3][4];
            for (size_t k = 0; k < 4; k++) {
                uint64_t at = points[held[(std::min)(i + k, held.size() - 1)]];
                for (uint32_t c = 0; c < 3; c++) xyz[c][k] = float(at >> 16 * c & 0xFFFF);
            }
            for (auto& four : xyz) volume->points.push_back(_mm_load_ps(four));
        }
        out.points = uint32_t(volume->points.size()) - out.point;
        volume->pieces.push_back(out);
    }
    return any && volume->pieces.size() > 1 ? volume : nullptr;
}

void Sweep(uint64_t frame) {
    g_swept = frame;
    std::erase_if(g_kept, [&](const auto& k) { return k.second.last + (k.second.built ? kKeptFrames : 2) < frame; });
}

// built the second frame it is seen: moving casters change on each
std::shared_ptr<const Volume> Find(const DrawArgs& a, uint64_t frame) {
    const StreamFetch& sf = a.streams[0];
    uint64_t key = SpanHash(a.indices, size_t(a.count) * (a.index32 ? 4 : 2), uint64_t(a.base_vertex));
    key = SpanHash(sf.data, sf.size - sf.first, key);
    {
        std::lock_guard lock(g_lock);
        // a new renderer counts from 0
        if (frame < g_swept || frame >= g_swept + kSweepFrames) Sweep(frame);
        auto [at, fresh] = g_kept.try_emplace(key);
        Kept& k = at->second;
        if (fresh) k.first = frame;
        k.last = frame;
        if (k.built) return k.volume;
        // one a frame: a build is slow
        if (k.first == frame || g_built == frame) return nullptr;
        g_built = frame;
    }
    std::shared_ptr<const Volume> volume = Build(a);
    std::lock_guard lock(g_lock);
    Kept& k = g_kept[key];
    k.last = frame;
    k.built = true;
    k.volume = volume;
    return volume;
}

void Range(const Volume& v, const Volume::Piece& p, const VolumeSpace& space, float& low, float& high) {
    __m128 x = _mm_set1_ps(space.by[0]);
    __m128 y = _mm_set1_ps(space.by[1]);
    __m128 z = _mm_set1_ps(space.by[2]);
    __m128 least = _mm_set1_ps(INFINITY);
    __m128 most = _mm_set1_ps(-INFINITY);
    for (uint32_t i = p.point; i < p.point + p.points; i += 3) {
        __m128 w = _mm_add_ps(_mm_mul_ps(v.points[i], x), _mm_mul_ps(v.points[i + 1], y));
        w = _mm_add_ps(w, _mm_mul_ps(v.points[i + 2], z));
        least = _mm_min_ps(least, w);
        most = _mm_max_ps(most, w);
    }
    alignas(16) float l[4];
    alignas(16) float m[4];
    _mm_store_ps(l, least);
    _mm_store_ps(m, most);
    low = *std::min_element(l, l + 4) + space.at;
    high = *std::max_element(m, m + 4) + space.at;
}

}  // namespace

bool IsVolume(const State& s, const DrawArgs& a) {
    if (!app::kGame.volume || s.ps || a.prim != kPrimTriangleList || !a.indices || a.joined) return false;
    if (a.count < kLeastIndices || a.count % 3 || !a.streams || !a.streams[0].data) return false;
    uint32_t c = s.Reg(kRbDepthControl);
    uint32_t m = s.Reg(kPaSuScModeCntl);
    // stencil, depth test, no depth write, two sides
    if (!Bits(c, 0, 1) || !Bits(c, 1, 1) || Bits(c, 2, 1) || !Bits(c, 7, 1)) return false;
    uint32_t function = Bits(c, 4, 3);
    if (function != 1 && function != 3 && function != 4 && function != 6) return false;
    // always, keep on both failures
    constexpr uint32_t kFace = 7 | 7 << 3 | 7 << 9;
    if ((Bits(c, 8, 12) & kFace) != 7 || (Bits(c, 20, 12) & kFace) != 7) return false;
    // one face adds, the other takes away, both wrapping
    uint32_t front = Bits(c, 14, 3);
    uint32_t back = Bits(c, 26, 3);
    if ((std::min)(front, back) != 6 || (std::max)(front, back) != 7) return false;
    // nothing culled, moved in depth or clipped by a plane
    return !Bits(m, 0, 2) && !Bits(m, 11, 2) && !Bits(s.Reg(kPaClClipCntl), 0, 6);
}

bool CutVolume(const State& s, const DrawArgs& a, uint64_t frame, VolumeCut& out) {
    const StreamFetch& sf = a.streams[0];
    VolumeSpace space;
    if (sf.size <= sf.first || sf.size - sf.first > kMostStream || !app::kGame.volume(s, a, space)) return false;
    uint32_t vte = s.Reg(kPaClVteCntl);
    float scale = Bits(vte, 4, 1) ? s.RegF(kPaClVportXScale + 4) : 1;
    float offset = Bits(vte, 5, 1) ? s.RegF(kPaClVportXScale + 5) : 0;
    // 1 less the console's depth, and has to grow with w
    float at = 1 - offset - scale * space.z_by_w;
    float over_w = -scale * space.z_at;
    if (!(over_w < 0)) return false;
    out.volume = Find(a, frame);
    if (!out.volume) return false;

    // seen from outside, or counted behind the scene
    uint32_t function = Bits(s.Reg(kRbDepthControl), 4, 3);
    bool before = function == 4 || function == 6;
    const Volume& v = *out.volume;
    struct Piece {
        float key;
        float near_z;
        float far_z;
        uint32_t piece;
    };
    thread_local std::vector<Piece> closed;
    closed.clear();
    out.order.clear();
    out.parts.clear();
    out.count = uint32_t(v.indices.size());
    VolumePart whole{0, 0, 0, 1};
    thread_local std::vector<uint32_t> rest;
    rest.clear();
    for (uint32_t i = 0; i < v.pieces.size(); i++) {
        float low = 0;
        float high = 0;
        if (v.pieces[i].closed) Range(v, v.pieces[i], space, low, high);
        float near_z = low > 0 ? at + over_w / low : 0;
        float far_z = high > 0 ? at + over_w / high : 0;
        // the near or far plane cuts it open
        if (low > 0 && near_z > kDepthSlack && far_z < 1) {
            float key = before ? far_z : -near_z;
            closed.push_back({key, near_z - kDepthSlack, (std::min)(far_z + kDepthSlack, 1.0f), i});
        } else {
            rest.push_back(i);
            whole.count += v.pieces[i].count;
        }
    }
    if (closed.empty()) return false;
    std::sort(closed.begin(), closed.end(), [](const Piece& l, const Piece& r) { return l.key < r.key; });
    uint32_t enough = (std::max)((out.count - whole.count) / kParts, kLeastPart);
    uint32_t first = 0;
    for (const Piece& p : closed) {
        if (out.parts.empty() || out.parts.back().count >= enough) out.parts.push_back({first, 0, p.near_z, p.far_z});
        VolumePart& part = out.parts.back();
        part.count += v.pieces[p.piece].count;
        part.near_z = (std::min)(part.near_z, p.near_z);
        part.far_z = (std::max)(part.far_z, p.far_z);
        first += v.pieces[p.piece].count;
        out.order.push_back(p.piece);
    }
    if (g_title_depth) {
        for (VolumePart& p : out.parts) p = {p.first, p.count, 1 - p.far_z, 1 - p.near_z};
    }
    whole.first = first;
    if (whole.count) out.parts.push_back(whole);
    out.order.insert(out.order.end(), rest.begin(), rest.end());
    return true;
}

void WriteIndices(const VolumeCut& cut, uint32_t* out) {
    for (uint32_t i : cut.order) {
        const Volume::Piece& p = cut.volume->pieces[i];
        std::memcpy(out, cut.volume->indices.data() + p.first, size_t(p.count) * 4);
        out += p.count;
    }
}

}  // namespace gpu
