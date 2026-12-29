// SPDX-License-Identifier: MIT
// What the ray_intersection instruction of Adreno 740 and later answers, written from its description and not from the code that
// makes the nodes or uses the answer: https://gitlab.freedesktop.org/freedreno/freedreno/-/wikis/a7xx-ray-tracing for the nodes
// and the words, the Vulkan specification (chapter Ray Traversal) for the flags and for which side of a triangle is its front.
// Distances are computed with doubles, which the hardware does not do. Bits that the description leaves open are ones here, so
// that nothing can rely on them. An instance is left out whenever its flags say that nothing in it can count, which the
// description only calls likely: so wrong flags are noticed.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace nm::air::test {

using Vec = std::array<double, 3>;
inline Vec operator-(const Vec &a, const Vec &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec cross(const Vec &a, const Vec &b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double dot(const Vec &a, const Vec &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

struct RayNode {
    const uint32_t *word; // 16 of them
    uint32_t bits(uint32_t first, uint32_t count) const { // first: counted from bit 0 of word 0
        uint64_t v = word[first / 32];
        if (first / 32 < 15) v |= uint64_t(word[first / 32 + 1]) << 32;
        return static_cast<uint32_t>(v >> first % 32 & ((1ull << count) - 1));
    }
    uint32_t type() const { return bits(15 * 32 + 24, 4); }
    bool instances() const { return type() & 1; }
    bool leaf() const { return type() & 2; }
    bool non_opaque() const { return type() & 4; }
    bool box_primitive() const { return type() & 8; }
    uint32_t extra_primitives() const { return bits(15 * 32 + 28, 4); }
    uint32_t children() const { return bits(15 * 32 + 8, 4); }
    // The bound of a child of an internal node, high: 0 minimum, 1 maximum
    double bound(uint32_t child, uint32_t high, uint32_t axis) const {
        const double base = std::bit_cast<float>(bits(32 + 16 * axis, 16) << 16);
        const int exponent = static_cast<int>(bits(14 * 32 + 16 + 8 * axis, 8));
        return base + std::ldexp(double(bits(80 + 8 * (6 * child + 3 * high + axis), 8)), exponent - 134);
    }
    Vec vertex(uint32_t n) const {
        return {std::bit_cast<float>(word[1 + 3 * n]), std::bit_cast<float>(word[2 + 3 * n]), std::bit_cast<float>(word[3 + 3 * n])};
    }
};

// Where a ray enters a box between `from` and `to`, or a negative number
inline double enters_box(const Vec &low, const Vec &high, const Vec &origin, const Vec &direction, double from, double to) {
    for (int c = 0; c < 3; ++c) {
        if (direction[c] == 0) {
            if (origin[c] < low[c] || origin[c] > high[c]) return -1;
            continue;
        }
        const double a = (low[c] - origin[c]) / direction[c], b = (high[c] - origin[c]) / direction[c];
        from = std::max(from, std::min(a, b));
        to = std::min(to, std::max(a, b));
    }
    return from <= to * (1 + 1e-14) ? from : -1;
}

// ray: origin, t_min, direction, t_max. flags: bits 0 to 3 primitives to test, 4 to 15 SPIR-V ray flags, 16 to 23 the mask for
// instances, 24 to 31 instance flags.
inline std::array<uint32_t, 5> ray_intersection(const RayNode &n, const float ray[8], uint32_t flags) {
    enum { kOpaque = 1, kNoOpaque = 2, kCullBack = 16, kCullFront = 32, kCullOpaque = 64, kCullNoOpaque = 128, kSkipTriangles = 256, kSkipBoxes = 512 };
    enum { kNoFaceCulling = 1, kFlipFacing = 2, kForceOpaque = 4, kForceNoOpaque = 8 };
    const Vec origin{ray[0], ray[1], ray[2]}, direction{ray[4], ray[5], ray[6]};
    const double t_min = ray[3], t_max = ray[7];
    std::array<uint32_t, 5> r{n.type() << 8, n.word[0], ~0u, ~0u, ~0u};
    if (!n.leaf()) {
        std::vector<std::pair<double, uint32_t>> hit;
        for (uint32_t i = 0; i < n.children(); ++i) {
            Vec low, high;
            for (uint32_t c = 0; c < 3; ++c) low[c] = n.bound(i, 0, c), high[c] = n.bound(i, 1, c);
            const double t = enters_box(low, high, origin, direction, t_min, t_max);
            if (t >= 0) hit.push_back({t, i});
        }
        std::sort(hit.rbegin(), hit.rend());
        const uint32_t count = static_cast<uint32_t>(hit.size());
        r[0] |= count << 4;
        r[3] = count ? 0xffffffe0u | (count * 3 + 5) : ~0u;
        for (uint32_t i = 0; i < count; ++i) r[3] = (r[3] & ~(7u << (8 + 3 * i))) | hit[i].second << (8 + 3 * i);
        if (count > 1) r[2] = std::bit_cast<uint32_t>(static_cast<float>(hit[count - 2].first));
        return r;
    }

    const uint32_t ray_flags = flags >> 4 & 0xfff, instance_flags = flags >> 24;
    if (n.instances()) {
        const uint32_t of = n.word[7]; // Bits 2 and 3: all in it is opaque, not opaque; 6: these are boxes; 8 to 15: the mask
        bool all_opaque = of & 4, all_non_opaque = of & 8;
        if (ray_flags & (kOpaque | kNoOpaque)) all_opaque = ray_flags & kOpaque, all_non_opaque = !all_opaque;
        const bool out = !(flags & 1) || !(of >> 8 & flags >> 16 & 0xff) || (all_opaque && ray_flags & kCullOpaque) || (all_non_opaque && ray_flags & kCullNoOpaque) ||
                         ray_flags & (of & 64 ? kSkipBoxes : kSkipTriangles);
        if (!out && enters_box(n.vertex(0), n.vertex(1), origin, direction, t_min, t_max) >= 0) r[0] |= 1u << 4;
        return r;
    }
    bool opaque = !n.non_opaque();
    if (instance_flags & kForceOpaque) opaque = true;
    if (instance_flags & kForceNoOpaque) opaque = false;
    if (ray_flags & kOpaque) opaque = true;
    if (ray_flags & kNoOpaque) opaque = false;
    r[0] = (r[0] & ~0x400u) | (opaque ? 0 : 0x400u); // and no primitive is left to test
    if (!(flags & 1) || ray_flags & (opaque ? kCullOpaque : kCullNoOpaque)) return r;
    if (n.box_primitive()) {
        if (!(ray_flags & kSkipBoxes) && enters_box(n.vertex(0), n.vertex(1), origin, direction, t_min, t_max) >= 0) r[0] |= 1u << 4;
        return r;
    }
    // Moeller and Trumbore
    const Vec e1 = n.vertex(1) - n.vertex(0), e2 = n.vertex(2) - n.vertex(0), p = cross(direction, e2);
    const double det = dot(e1, p);
    if (ray_flags & kSkipTriangles || det == 0) return r;
    const Vec s = origin - n.vertex(0), q = cross(s, e1);
    const double u = dot(s, p) / det, v = dot(direction, q) / det, t = dot(e2, q) / det;
    if (!(u >= 0 && v >= 0 && u + v <= 1 && t >= t_min && t <= t_max)) return r;
    // The front is where the vertices are clockwise for the ray in a left-handed coordinate system: where the normal
    // (v1 - v0) x (v2 - v0) points against the ray, which is where det is positive.
    const bool front = (det > 0) != ((instance_flags & kFlipFacing) != 0);
    if (!(instance_flags & kNoFaceCulling) && ray_flags & (front ? kCullFront : kCullBack)) return r;
    r[0] |= 1u << 4 | (front ? 0 : 1u << 12);
    r[2] = std::bit_cast<uint32_t>(static_cast<float>(t));
    r[3] = std::bit_cast<uint32_t>(static_cast<float>(u));
    r[4] = std::bit_cast<uint32_t>(static_cast<float>(v));
    return r;
}

// The distance at which a ray hits a triangle, with the volumes of the tetrahedra between the ray and the edges instead: another
// way to the same answer. Negative: not at all.
inline double hits_triangle(const Vec &a, const Vec &b, const Vec &c, const Vec &origin, const Vec &direction) {
    const Vec pa = a - origin, pb = b - origin, pc = c - origin;
    // Use the local edge before subtracting a distant origin. For a tiny
    // triangle, pa, pb and pc can all round to the same vector; a contracted
    // cross product can then invent a nonzero volume even for parallel inputs.
    const double u = dot(direction, cross(c - b, pb)), v = dot(direction, cross(a - c, pc)), w = dot(direction, cross(b - a, pa));
    if ((u < 0 || v < 0 || w < 0) && (u > 0 || v > 0 || w > 0)) return -1;
    const double sum = u + v + w;
    return sum == 0 ? -1 : (u * dot(pa, direction) + v * dot(pb, direction) + w * dot(pc, direction)) / (sum * dot(direction, direction));
}

// A matrix of three rows of four, for places and, without its last column, for directions
using Matrix = std::array<std::array<double, 4>, 3>;
inline Vec apply(const Matrix &m, const Vec &v, double place) {
    Vec r;
    for (int i = 0; i < 3; ++i) r[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] + m[i][3] * place;
    return r;
}

} // namespace nm::air::test
