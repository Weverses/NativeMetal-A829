// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host test of nm_icb.h: layout of an indirect command buffer, ranges a shader wrote, address -> buffer. Build and run:
//   c++ -std=c++20 -Wall -Wextra -I../../schema/include tests/nm_icb_test.cpp -o /tmp/nm_icb_test && /tmp/nm_icb_test
#include "../nm_icb.h"

#include <cstdio>
#include <cstring>
#include <random>

static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

int main() {
    for (uint32_t chip : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID, NM_ADRENO829_CHIP_ID,
                          NM_ADRENO830_CHIP_ID, NM_ADRENO840_CHIP_ID}) {
        check(!nm_icb_compute_enabled(NmIcbPolicy::Off, chip), "explicit off disables compute commands");
        check(nm_icb_compute_enabled(NmIcbPolicy::Enabled, chip), "explicit on enables compute commands");
        check(nm_icb_compute_enabled(NmIcbPolicy::Automatic, chip) == (chip != NM_ADRENO829_CHIP_ID),
              "only A829 requires opt-in for compute commands");
    }
    NmIcbHeader h{};
    uint64_t bytes = 0;
    // Nothing of one command may touch anything of another, for every number of slots.
    for (uint32_t v = 0; v <= 31; v += 5) {
        for (uint32_t f = 0; f <= 31; f += 7) {
            for (uint32_t t = 0; t <= 31; t += 10) {
                check(nm_icb_make_header(3, v, f, t, &h, &bytes), "a normal size is accepted");
                check(h.stride % 16 == 0 && h.stride >= sizeof(NmIcbCommand) + 16 * (v + f) + 4 * t, "a command holds its slots");
                check(bytes == 64 + 3ull * h.stride, "size of the memory");
                std::vector<uint8_t> memory(bytes, 0);
                const NmIcbView one = nm_icb_view(memory.data(), h, 1);
                std::vector<int> owner(bytes, 0);
                auto claim = [&](const void *p, size_t n) {
                    const size_t at = (size_t)((const uint8_t *)p - memory.data());
                    check(at >= 64 + h.stride && at + n <= 64 + 2ull * h.stride, "inside the second command");
                    for (size_t i = 0; i < n; ++i) check(owner[at + i]++ == 0, "fields do not overlap");
                };
                claim(one.command(), sizeof(NmIcbCommand));
                for (uint32_t i = 0; i < v; ++i) claim(one.vertex(i), 16);
                for (uint32_t i = 0; i < f; ++i) claim(one.fragment(i), 16);
                for (uint32_t i = 0; i < t; ++i) claim(one.threadgroupLength(i), 4);
            }
        }
    }
    check(!nm_icb_make_header(0, 1, 1, 0, &h, &bytes) && !nm_icb_make_header(1, 32, 0, 0, &h, &bytes) &&
          !nm_icb_make_header(~0ull, 0, 0, 0, &h, &bytes), "nonsense is refused");
    check(NM_ICB_OP_NONE == 0, "zeros are an empty command");

    // Ranges
    auto same = [](NmIcbRange r, uint32_t first, uint32_t count) { return r.count == count && (count == 0 || r.first == first); };
    check(same(nm_icb_clip_range(0, 5, 8), 0, 5) && same(nm_icb_clip_range(6, 5, 8), 6, 2) && same(nm_icb_clip_range(8, 1, 8), 0, 0) &&
          same(nm_icb_clip_range(3, 0, 8), 3, 0) && same(nm_icb_clip_range(0xffffffffu, 0xffffffffu, 8), 0, 0) &&
          same(nm_icb_clip_range(1, ~0ull, 8), 1, 7), "ranges are cut to the commands there are");

    // Addresses: against a search through all ranges
    std::mt19937_64 rng(7);
    for (int round = 0; round < 200; ++round) {
        std::vector<NmVaRange> ranges;
        const uint32_t n = (uint32_t)(rng() % 60);
        for (uint32_t i = 0; i < n; ++i) ranges.push_back({0x100000000ull + rng() % 4000, 1 + rng() % (round % 2 ? 40 : 2000), i});
        const std::vector<NmVaRange> all = ranges;
        NmVaIndex index;
        index.assign(std::move(ranges));
        for (int probe = 0; probe < 200; ++probe) {
            const uint64_t a = 0x100000000ull + rng() % 6500 - 100;
            uint64_t end = 0;
            for (const NmVaRange &r : all)
                if (a >= r.start && a < r.start + r.bytes) end = std::max(end, r.start + r.bytes);
            const NmVaRange *hit = index.find(a);
            check(end == 0 ? hit == nullptr
                           : hit && a >= hit->start && hit->start + hit->bytes == end && !std::memcmp(hit, &all[hit->id], sizeof(uint64_t) * 2),
                  "the buffer that reaches furthest");
        }
    }

    if (failures) return std::fprintf(stderr, "nm_icb_test: %d failures\n", failures), 1;
    std::printf("nm_icb_test: PASS\n");
    return 0;
}
