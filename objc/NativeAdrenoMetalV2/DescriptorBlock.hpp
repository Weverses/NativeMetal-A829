// Where the bindless tables of successive draws go.
//
// A table is indexed by fixed slot numbers: buffers from 0, textures from 32, samplers from 160, 64 bytes each. A draw with
// one texture therefore spans about 10 KiB and uses five slots. A page with thousands of small draws a frame filled tens of
// megabytes that way, and paid for it with fresh pages and cache misses on both sides. This block keeps one bit per slot
// and gives each table the lowest base at which its slots fall into holes the earlier tables left.
#pragma once

#include <cstdint>
#include <cstring>

struct NMDescBlock {
    static constexpr uint32_t kSlotBytes = 64u;
    static constexpr uint32_t kMaxSlots = 1024u;   // 64 KiB
    static constexpr uint32_t kTableSlots = 256u;  // the mask covers no more

    uint32_t slots = 0u;                           // in this block, 0: none
    uint32_t from = 0u;                            // the search starts here, a multiple of 64
    uint64_t taken[kMaxSlots / 64u + 1u] = {};

    void reset(uint32_t count) {
        slots = count < kMaxSlots ? count : kMaxSlots;
        from = 0u;
        std::memset(taken, 0, sizeof(taken));
    }

    // used: bit i set = the table uses slot i; none at or above span. Takes the slots and returns true, or false when the
    // block has no such base.
    bool place(const uint64_t used[kTableSlots / 64u], uint32_t span, uint32_t *base) {
        if (span == 0u || span > kTableSlots || span > slots) return false;
        const uint32_t last = slots - span;        // the highest base
        for (uint32_t at = from; at <= last; at += 64u) {
            // Bit k of `ok`: base at + k is free for every slot of the table.
            uint64_t ok = last - at >= 63u ? ~0ULL : (2ULL << (last - at)) - 1ULL;
            for (uint32_t w = 0u; w < kTableSlots / 64u && ok != 0ULL; ++w) {
                for (uint64_t m = used[w]; m != 0ULL && ok != 0ULL; m &= m - 1ULL) {
                    const uint32_t slot = at + (w << 6u) + static_cast<uint32_t>(__builtin_ctzll(m));
                    const uint32_t i = slot >> 6u, s = slot & 63u;
                    uint64_t busy = taken[i] >> s;
                    if (s != 0u && i + 1u < sizeof(taken) / sizeof(taken[0])) busy |= taken[i + 1u] << (64u - s);
                    ok &= ~busy;
                }
            }
            if (ok == 0ULL) continue;
            *base = at + static_cast<uint32_t>(__builtin_ctzll(ok));
            for (uint32_t w = 0u; w < kTableSlots / 64u; ++w) {
                for (uint64_t m = used[w]; m != 0ULL; m &= m - 1ULL) {
                    const uint32_t slot = *base + (w << 6u) + static_cast<uint32_t>(__builtin_ctzll(m));
                    taken[slot >> 6u] |= 1ULL << (slot & 63u);
                }
            }
            from = at;
            return true;
        }
        return false;
    }
};
