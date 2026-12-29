// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <cstdint>
#include <cstring>
#include <cstddef>

// TILE6_3 (no UBWC) on OPD2515. An element is one RGBA8 texel or one
// opaque 4x4 BC block, never a decoded colour. The A829 profile selects
// eight channels, highest bank bit 16 and bank swizzle levels 2+3.
// Layout reference: Mesa freedreno/fdl/fd6_tiled_memcpy.cc.
namespace nm_a829_tiled {

// A 4x4 macrotile contains 16 tiles of 64 bytes x 4 rows each.
// The bank XOR is enabled only when the *whole* row of macrotiles
// spans an integral number of banks, so it never escapes that row.
template<unsigned cpp>
inline size_t tileOffset(unsigned x, unsigned y, size_t pitch) {
    unsigned col = x / (64 / cpp), row = y / 4;
    unsigned tile = ((col & 1) * 7) ^ ((row & 1) * 6) ^ (((row >> 1) & 1) * 3);
    if constexpr (cpp < 16) tile ^= (col & 6) ^ (row & 4);
    size_t offset = (col / 2) * 2048 + tile * 256;
    if (!(pitch % 4096)) offset ^= size_t((y >> 4) & 1) << 15;
    if (!(pitch % 8192)) offset ^= size_t((y >> 5) & 1) << 16;
    return (y & ~15u) * pitch + offset;
}

// Each 4x4 square is four 2x2 quads, each quad two adjacent
// pairs of elements. memcpy also works on unaligned client data.
template<bool upload, unsigned cpp>
inline void copyTile(uint8_t *dst, const uint8_t *src, size_t stride) {
    for (unsigned x = 0; x < 64 / cpp; x += 4) {
        for (unsigned y = 0; y < 4; ++y) {
            const unsigned off = (x * 4 + (y / 2) * 8 + (y & 1) * 2) * cpp;
            const size_t row = y * stride + x * cpp;
            if constexpr (upload) {
                std::memcpy(dst + off, src + row, 2 * cpp);
                std::memcpy(dst + off + 4 * cpp, src + row + 2 * cpp, 2 * cpp);
            } else {
                std::memcpy(dst + row, src + off, 2 * cpp);
                std::memcpy(dst + row + 2 * cpp, src + off + 4 * cpp, 2 * cpp);
            }
        }
    }
}

// Caller checks the region and the padded mip extent. A clipped tile
// must preserve both its neighbours and any padding in the client's rows.
template<bool upload, unsigned cpp>
inline void copy(uint8_t *dst, const uint8_t *src, size_t pitch, size_t stride,
                 unsigned x0, unsigned y0, unsigned width, unsigned height) {
    static_assert(cpp == 4 || cpp == 8 || cpp == 16);
    constexpr unsigned tileWidth = 64 / cpp;
    const unsigned x1 = x0 + width, y1 = y0 + height;
    for (unsigned y = y0 & ~3u; y < y1; y += 4) {
        for (unsigned x = x0 & ~(tileWidth - 1); x < x1; x += tileWidth) {
            const size_t tile = tileOffset<cpp>(x, y, pitch);
            if (x >= x0 && x + tileWidth <= x1 && y >= y0 && y + 4 <= y1) {
                const size_t row = (y - y0) * stride + (x - x0) * cpp;
                copyTile<upload, cpp>(dst + (upload ? tile : row), src + (upload ? row : tile), stride);
                continue;
            }
            for (unsigned j = y < y0 ? y0 : y; j < y + 4 && j < y1; ++j) {
                for (unsigned i = x < x0 ? x0 : x; i < x + tileWidth && i < x1; ++i) {
                    const size_t row = (j - y0) * stride + (i - x0) * cpp;
                    const unsigned col = i - x;
                    const size_t pixel = tile + ((col & 12) * 4 + (j & 2) * 4 +
                                                 (col & 2) * 2 + (j & 1) * 2 + (col & 1)) * cpp;
                    std::memcpy(dst + (upload ? pixel : row), src + (upload ? row : pixel), cpp);
                }
            }
        }
    }
}
} // namespace nm_a829_tiled
