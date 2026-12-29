// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <cstdint>
#include <cstring>
#include <cstddef>

// RGBA8 TILE6_3 (no compression) on OPD2515. The A829 profile selects
// eight channels, highest bank bit 16 and bank swizzle levels 2+3.
// Layout reference: Mesa freedreno/fdl/fd6_tiled_memcpy.cc.
namespace nm_a829_tiled {

// A 64x16 macrotile contains 16 tiles of 16x4 texels, 256 bytes each.
// The bank XOR is enabled only when the *whole* row of macrotiles
// spans an integral number of banks, so it never escapes that row.
inline size_t tileOffset(unsigned x, unsigned y, size_t pitch) {
    unsigned col = x / 16, row = y / 4;
    unsigned tile = ((col & 1) * 7) ^ (col & 6) ^ ((row & 1) * 6) ^
                    (((row >> 1) & 1) * 3) ^ (row & 4);
    size_t offset = (col / 2) * 2048 + tile * 256;
    if (!(pitch % 4096)) offset ^= size_t((y >> 4) & 1) << 15;
    if (!(pitch % 8192)) offset ^= size_t((y >> 5) & 1) << 16;
    return (y & ~15u) * pitch + offset;
}

// Each 4x4 square is four 2x2 quads, each quad two adjacent
// pairs of pixels. Eight-byte copies also work on unaligned client data.
template<bool upload>
inline void copyTile(uint8_t *dst, const uint8_t *src, size_t stride) {
    for (unsigned x = 0; x < 16; x += 4) {
        for (unsigned y = 0; y < 4; ++y) {
            const unsigned off = x * 16 + (y / 2) * 32 + (y & 1) * 8;
            const size_t row = y * stride + x * 4;
            if constexpr (upload) {
                std::memcpy(dst + off, src + row, 8);
                std::memcpy(dst + off + 16, src + row + 8, 8);
            } else {
                std::memcpy(dst + row, src + off, 8);
                std::memcpy(dst + row + 8, src + off + 16, 8);
            }
        }
    }
}

// Caller checks the region and the padded mip extent. A clipped tile
// must preserve both its neighbours and any padding in the client's rows.
template<bool upload>
inline void copy(uint8_t *dst, const uint8_t *src, size_t pitch, size_t stride,
                 unsigned x0, unsigned y0, unsigned width, unsigned height) {
    const unsigned x1 = x0 + width, y1 = y0 + height;
    for (unsigned y = y0 & ~3u; y < y1; y += 4) {
        for (unsigned x = x0 & ~15u; x < x1; x += 16) {
            const size_t tile = tileOffset(x, y, pitch);
            if (x >= x0 && x + 16 <= x1 && y >= y0 && y + 4 <= y1) {
                const size_t row = (y - y0) * stride + (x - x0) * 4;
                copyTile<upload>(dst + (upload ? tile : row), src + (upload ? row : tile), stride);
                continue;
            }
            for (unsigned j = y < y0 ? y0 : y; j < y + 4 && j < y1; ++j) {
                for (unsigned i = x < x0 ? x0 : x; i < x + 16 && i < x1; ++i) {
                    const size_t row = (j - y0) * stride + (i - x0) * 4;
                    const size_t pixel = tile + (i & 12) * 16 + (j & 2) * 16 +
                                         (i & 2) * 8 + (j & 1) * 8 + (i & 1) * 4;
                    std::memcpy(dst + (upload ? pixel : row), src + (upload ? row : pixel), 4);
                }
            }
        }
    }
}
} // namespace nm_a829_tiled
