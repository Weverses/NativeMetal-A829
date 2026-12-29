// SPDX-License-Identifier: MIT
#include "pm4_a8xx/ib_writer.hpp"

#include <cassert>

static void check_idle_boundary() {
    nm::pm4_a8xx::IbLimits limits;
    limits.chip_id = NM_ADRENO829_CHIP_ID;
    limits.emit_ib1_preamble = false;
    limits.max_dwords_per_ib = 32;
    nm::pm4_a8xx::IbWriter writer(limits);
    assert(writer.ensure_budget(9, 0, 0, 0) == NM_EMIT_OK);
    assert(writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0) == NM_EMIT_OK);
    assert(writer.last_pkt_was_wfi());
    const uint32_t payload = pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0);
    assert(writer.emit_pkt7(CP_NOP, &payload, 1) == NM_EMIT_OK);
    assert(!writer.last_pkt_was_wfi()); // A lookalike in the payload is not a wait.
    assert(writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0) == NM_EMIT_OK);
    assert(writer.emit_context_reg_bunch({{0x8000u, 0u}}) == NM_EMIT_OK);
    assert(!writer.last_pkt_was_wfi());
    assert(writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0) == NM_EMIT_OK);
    const auto prior = writer.word_count();
    assert(writer.ensure_budget(26, 0, 0, 0) == NM_EMIT_OK);
    // A continuation emits its own invalidation + wait even without
    // a preamble. Do not mistake the previous segment's wait for it.
    assert(writer.segment_count() == 2);
    assert(writer.word_count() > prior + 1);
    assert(writer.last_pkt_was_wfi());
}

int main() {
    check_idle_boundary();
    nm::pm4_a8xx::IbWriter writer;
    assert(writer.emit_context_reg_bunch(nullptr, 0) == NM_EMIT_ERR_INVALID_ARGUMENT);
    assert(writer.emit_context_reg_bunch({{0u, 42u}}) == NM_EMIT_OK);
    assert(writer.ensure_budget(5, 0, 0, 0) == NM_EMIT_OK);
    const auto base = writer.word_count();
    assert(writer.emit_context_reg_bunch({{0u, 1u}, {0x8000u, 0u}, {0x840au, 1u}}) ==
           NM_EMIT_ERR_INVALID_ARGUMENT);
    assert(writer.word_count() == base);

    // The packet limit applies to live registers, not table slots. Preserve
    // repeated writes and zero values while dropping only placeholder slots.
    std::vector<std::pair<uint32_t, uint32_t>> slots(8193, {0u, 7u});
    slots[1] = {0x8000u, 0u};
    slots[8191] = {0x8000u, 17u};
    assert(writer.emit_context_reg_bunch(slots) == NM_EMIT_OK);
    assert(writer.word_count() == base + 5);
    slots.assign(8192, {0x8000u, 0u});
    assert(writer.emit_context_reg_bunch(slots) == NM_EMIT_ERR_INVALID_ARGUMENT);
    assert(writer.word_count() == base + 5);
    nm::pm4_a8xx::SegmentedBatch batch;
    assert(writer.finish(batch) == NM_EMIT_OK);
    const auto *packet = batch.words.data() + base;
    assert((packet[0] & 0x3fffu) == 4u);
    assert(packet[1] == 0x8000u && packet[2] == 0u);
    assert(packet[3] == 0x8000u && packet[4] == 17u);
}
