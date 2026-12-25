// SPDX-License-Identifier: MIT AND BSD-2-Clause-Patent
// Compute image-store layout based on sqlsec/Snapdragon-Hackintosh
// tools/stage4-native-metal/X1EMipWrite.hpp (eaa3489), from UniXNU/NativeMetal.
// See LICENSE and LICENSE.sqlsec.
#pragma once

#include <cstdint>
#include <cstring>

namespace nm::mip {

constexpr uint32_t textures = 128;
constexpr uint32_t levels = 16;
constexpr uint32_t after_arguments = 1280;

// Keep the original single-store table. In fixed-slot mode 200..231 are
// free (no argument promotion). Never overlap Tier 1 members at 256..1279.
constexpr uint32_t slot(uint32_t ordinal) {
    return ordinal < 3 ? 232 - levels * ordinal : after_arguments + levels * (ordinal - 3);
}
static_assert(slot(textures - 1) + levels <= UINT16_MAX);

struct Layout {
    uint16_t base[textures];
    uint16_t count;

    // Reflection can come from a disk cache. Require exactly the same
    // contiguous allocation sequence as the compiler, with no duplicates.
    bool append(uint32_t index, uint32_t start, uint32_t length) {
        if (index >= textures || base[index] || length != levels || start != slot(count)) return false;
        base[index] = static_cast<uint16_t>(start);
        ++count;
        return true;
    }

    uint32_t end() const {
        if (!count) return 0;
        return slot(count <= 3 ? 0 : count - 1) + levels;
    }

    bool matches(const Layout &other) const {
        return count == other.count && (!count || !std::memcmp(base, other.base, sizeof(base)));
    }
};

} // namespace nm::mip
