// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <map>

namespace nm {

// Handles remain ordinary descriptor indices. Slot zero is the null texture.
// Free ranges are keyed by exclusive end, so a one-slot allocation normally
// just advances begin()'s cursor without allocating a map node.
class Tier2TextureSlots {
    std::map<uint32_t, uint32_t> free_{{capacity, 1u}};

public:
    static constexpr uint32_t capacity = 65536;

    uint32_t allocate(uint32_t count) {
        if (!count) return 0;
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            uint32_t first = it->second;
            if (count > it->first - first) continue;
            it->second += count;
            if (it->second == it->first) free_.erase(it);
            return first;
        }
        return 0;
    }

    // Called only when every GPU submission using the span has retired.
    void release(uint32_t first, uint32_t count) {
        const uint32_t end = first + count;
        auto next = free_.lower_bound(first);
        if (next != free_.end() && next->first == first) {
            first = next->second;
            next = free_.erase(next);
        }
        if (next != free_.end() && next->second == end) next->second = first;
        else free_.emplace_hint(next, end, first);
    }
};

} // namespace nm
