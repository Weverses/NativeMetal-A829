// SPDX-License-Identifier: BSD-2-Clause-Patent
// Indirect command buffers: the parts that need no Metal. Laying one out, finding a command in it, checking a range that a
// shader wrote, and finding the buffer behind a GPU address. The memory itself is described in native_metal/icb_layout.h.
// Pure functions, shared by the front end and its host test.
#ifndef NM_ICB_H
#define NM_ICB_H

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "native_metal/icb_layout.h"
#include "native_metal/resource_contract.h"

// Compute replay has a kernel buffer table but no per-command texture
// table. On A829, mixed workloads can lose a texture and shift all later
// buffer bindings when clients select this path. Keep draws independent.
enum class NmIcbPolicy { Off, Automatic, Enabled };

static inline bool nm_icb_compute_enabled(NmIcbPolicy policy, uint32_t chip) {
    return policy == NmIcbPolicy::Enabled ||
           (policy == NmIcbPolicy::Automatic && chip != NM_ADRENO829_CHIP_ID);
}

static constexpr uint64_t kNmIcbMaxCommands = 1u << 20;
static constexpr uint64_t kNmIcbMaxBytes = 1u << 30;

// Header for `commands` commands with room for so many buffers each. False: too many of something.
static inline bool nm_icb_make_header(uint64_t commands, uint64_t vertexOrKernelSlots, uint64_t fragmentSlots, uint64_t threadgroupSlots,
                                      NmIcbHeader *out, uint64_t *outBytes) {
    if (commands == 0 || commands > kNmIcbMaxCommands || vertexOrKernelSlots > NM_ICB_MAX_BUFFER_SLOTS ||
        fragmentSlots > NM_ICB_MAX_BUFFER_SLOTS || threadgroupSlots > NM_ICB_MAX_BUFFER_SLOTS)
        return false;
    NmIcbHeader h{};
    h.magic = NM_ICB_MAGIC;
    h.command_count = (uint32_t)commands;
    h.vertex_slots = (uint32_t)vertexOrKernelSlots;
    h.fragment_slots = (uint32_t)fragmentSlots;
    h.threadgroup_slots = (uint32_t)threadgroupSlots;
    h.fragment_offset = (uint32_t)(sizeof(NmIcbCommand) + sizeof(NmIcbBinding) * vertexOrKernelSlots);
    h.threadgroup_offset = (uint32_t)(h.fragment_offset + sizeof(NmIcbBinding) * fragmentSlots);
    h.stride = (h.threadgroup_offset + 4u * h.threadgroup_slots + 15u) & ~15u;
    const uint64_t bytes = sizeof(NmIcbHeader) + commands * h.stride;
    if (bytes > kNmIcbMaxBytes) return false;
    *out = h;
    *outBytes = bytes;
    return true;
}

static inline uint64_t nm_icb_command_offset(const NmIcbHeader &h, uint64_t index) { return sizeof(NmIcbHeader) + index * h.stride; }

// The commands of a location/length pair that exist: a shader may have written anything.
struct NmIcbRange {
    uint32_t first, count;
};
static inline NmIcbRange nm_icb_clip_range(uint64_t location, uint64_t length, uint32_t commandCount) {
    if (location >= commandCount) return {0u, 0u};
    return {(uint32_t)location, (uint32_t)std::min<uint64_t>(length, commandCount - location)};
}

// One command in memory. The caller has checked the index.
struct NmIcbView {
    uint8_t *base;
    const NmIcbHeader *h;
    NmIcbCommand *command() const { return (NmIcbCommand *)base; }
    NmIcbBinding *vertex(uint32_t slot) const { return (NmIcbBinding *)(base + sizeof(NmIcbCommand)) + slot; }
    NmIcbBinding *fragment(uint32_t slot) const { return (NmIcbBinding *)(base + h->fragment_offset) + slot; }
    uint32_t *threadgroupLength(uint32_t slot) const { return (uint32_t *)(base + h->threadgroup_offset) + slot; }
};
static inline NmIcbView nm_icb_view(void *memory, const NmIcbHeader &h, uint64_t index) {
    return {(uint8_t *)memory + nm_icb_command_offset(h, index), &h};
}

// Which buffer a GPU address belongs to. Buffers may overlap (aliased heaps, a buffer over a texture's memory); then the one
// that reaches furthest behind the address is taken, so that nothing a shader could read is cut off.
struct NmVaRange {
    uint64_t start, bytes;
    uint32_t id;
};
class NmVaIndex {
public:
    void assign(std::vector<NmVaRange> &&ranges) {
        r_ = std::move(ranges);
        std::sort(r_.begin(), r_.end(), [](const NmVaRange &a, const NmVaRange &b) { return a.start < b.start; });
        reach_.resize(r_.size());
        uint64_t reach = 0;
        for (size_t i = 0; i < r_.size(); ++i) reach_[i] = reach = std::max(reach, r_[i].start + r_[i].bytes);
    }
    const NmVaRange *find(uint64_t address) const {
        const auto after = std::upper_bound(r_.begin(), r_.end(), address, [](uint64_t a, const NmVaRange &b) { return a < b.start; });
        const NmVaRange *best = nullptr;
        for (size_t i = (size_t)(after - r_.begin()); i-- > 0 && reach_[i] > address;) {
            const uint64_t end = r_[i].start + r_[i].bytes;
            if (end > address && (!best || end > best->start + best->bytes)) best = &r_[i];
        }
        return best;
    }

private:
    std::vector<NmVaRange> r_;
    std::vector<uint64_t> reach_;  // the furthest end of this range and all before it
};

#endif  // NM_ICB_H
