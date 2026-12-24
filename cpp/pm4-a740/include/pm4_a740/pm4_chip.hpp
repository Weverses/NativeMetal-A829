// SPDX-License-Identifier: MIT
// Chip template parameter of the PM4 emitter (NM0: pm4-a740 templated for A7XX / A8XX).
//
// The emitter translation units (ib_writer.cpp, emitter.cpp, sysmem_3d.cpp, gmem_a740.cpp) build every
// register through Mesa 85fda3b's per-chip pack templates (`FOO(NM_PM4_CHIP, ...)`, `__FOO<NM_PM4_CHIP>`),
// so each TU is one instantiation of `template <chip CHIP>` over the whole emitter:
//   - default: NM_PM4_CHIP = A7XX (Adreno 740 / 750), namespace nm::pm4, C ABI nm_pm4_a740_* (unchanged);
//   - cpp/pm4-a8xx/src/*_a8xx.cpp re-include the same TUs after pm4_a8xx/a8xx_instance.h, which sets
//     NM_PM4_CHIP = A8XX, maps the namespace to nm::pm4_a8xx and the C ABI to nm_pm4_a8xx_* / nm_a8xx_*.
// Gen8-only state goes under `if constexpr (nm::kPm4Gen8)`.
#pragma once

#ifndef NM_PM4_CHIP
#define NM_PM4_CHIP A7XX
#endif
#ifndef NM_PM4_GEN8
#define NM_PM4_GEN8 0
#endif

// A register that exists only up to A7XX (a6xx.xml variants exclude A8XX): on the A8XX instance the
// builder is not even called (it would assert "invalid variant") and the slot is { .reg = 0 }, which
// the emit loops skip.
#if NM_PM4_GEN8
#define NM_PM4_GEN7_ONLY(...) (fd_reg_pair{})
#else
#define NM_PM4_GEN7_ONLY(...) __VA_ARGS__
#endif

#include <cstdint>

#include "adreno_common.xml.h"
#include "native_metal/resource_contract.h"

namespace nm {
inline constexpr enum chip kPm4Chip = NM_PM4_CHIP;
inline constexpr bool kPm4Gen8 = (kPm4Chip == A8XX);
static_assert(kPm4Gen8 == (NM_PM4_GEN8 != 0), "NM_PM4_GEN8 must match NM_PM4_CHIP");

// Chip-profile values the emitter instance bakes in (rust backend chip.rs mirrors them):
// the address base of a GMEM (TILE6_2) read as a texture (fb fetch, MSAA A2D resolve), and the chip an
// instance plans for when none is given. A7XX reads GMEM at its GPU VA (gmem_base 0x0100_0000 + offset);
// gen8 takes the raw GMEM offset when the tile mode is TILE6_2 (Turnip tu_emit_input_attachments /
// tu_clear_blit.cc: "For gen8, address is simply gmem_offset", CHIP < A8XX adds gmem_base).
inline constexpr uint64_t kPm4GmemBase = kPm4Gen8 ? 0ULL : NM_ADRENO740_GMEM_BASE;
inline constexpr uint32_t kPm4DefaultChipId = kPm4Gen8 ? NM_ADRENO840_CHIP_ID : NM_ADRENO740_CHIP_ID;
static_assert(NM_ADRENO830_GMEM_BASE == NM_ADRENO840_GMEM_BASE && NM_ADRENO829_GMEM_BASE == NM_ADRENO840_GMEM_BASE,
              "one GMEM base per A8XX instance");

// The A8XX numbers that differ between chips of one emitter instance (Mesa 1b7dfc3d freedreno_devices.py: the A829,
// A830 and A840 entries, a8xx_vpc_cache_med / _lg). An id without a row of its own gets the A830's, as before.
struct A8xxChipParams {
    bool gen2;                                      // a8xx_gen2 (A840, A829); else a8xx_gen1 (A830)
    uint32_t gmem_bytes, num_ccu, num_slices;
    uint32_t tile_align_w, tile_align_h, tile_max_w, tile_max_h;
    uint32_t sysmem_vpc_pos_buf_size, sysmem_vpc_bv_pos_buf_size, gmem_vpc_bv_pos_buf_size;
};

inline constexpr A8xxChipParams a8xx_chip_params(uint32_t chip_id) {
    if (chip_id == NM_ADRENO829_CHIP_ID) {
        return {true, NM_ADRENO829_GMEM_BYTES, NM_ADRENO829_NUM_CCU, NM_ADRENO829_NUM_SLICES,
                NM_ADRENO829_TILE_ALIGN_W, NM_ADRENO829_TILE_ALIGN_H, NM_ADRENO829_TILE_MAX_W, NM_ADRENO829_TILE_MAX_H,
                48u * 1024u, 24u * 1024u, 24u * 1024u};
    }
    if (chip_id == NM_ADRENO840_CHIP_ID) {
        return {true, NM_ADRENO840_GMEM_BYTES, NM_ADRENO840_NUM_CCU, NM_ADRENO840_NUM_SLICES,
                NM_ADRENO840_TILE_ALIGN_W, NM_ADRENO840_TILE_ALIGN_H, NM_ADRENO840_TILE_MAX_W, NM_ADRENO840_TILE_MAX_H,
                64u * 1024u, 32u * 1024u, 32u * 1024u};
    }
    return {false, NM_ADRENO830_GMEM_BYTES, NM_ADRENO830_NUM_CCU, NM_ADRENO830_NUM_SLICES,
            NM_ADRENO830_TILE_ALIGN_W, NM_ADRENO830_TILE_ALIGN_H, NM_ADRENO830_TILE_MAX_W, NM_ADRENO830_TILE_MAX_H,
            64u * 1024u, 32u * 1024u, 32u * 1024u};
}

// Gen8 GMEM / CCU / VPC carve-out of one mode (Mesa 85fda3b fd6_gmem_cache.h __calc_gmem_cache_offsets
// for chip 8, freedreno_devices.py a8xx_gen1 / a8xx_gen2; mirrors rust backend chip.rs Gen8CcuLayout).
struct A8xxCcuConfig {
    uint32_t vpc_attr_buf_size, vpc_attr_buf_offset;
    uint32_t vpc_pos_buf_size, vpc_pos_buf_offset;
    uint32_t vpc_bv_pos_buf_size, vpc_bv_pos_buf_offset;
    uint32_t color_cache_fraction, color_ccu_offset;   // enum a6xx_ccu_cache_size value
    uint32_t depth_cache_fraction, depth_ccu_offset;
    uint32_t usable_gmem_bytes;                         // GMEM below the carve-out
};

inline constexpr A8xxCcuConfig a8xx_ccu_config(uint32_t chip_id, bool gmem_mode) {
    const A8xxChipParams p = a8xx_chip_params(chip_id);
    const uint32_t gmem_bytes = p.gmem_bytes;
    const uint32_t num_ccu = p.num_ccu;
    A8xxCcuConfig c{};
    uint32_t color_per_ccu = 0, depth_per_ccu = 0;
    if (gmem_mode) {
        c.vpc_attr_buf_size = 49152u; c.vpc_pos_buf_size = 24576u; c.vpc_bv_pos_buf_size = p.gmem_vpc_bv_pos_buf_size;
        c.color_cache_fraction = 3u /* EIGHTH */; color_per_ccu = 16u * 1024u;
        c.depth_cache_fraction = 0u /* FULL */;   depth_per_ccu = 256u * 1024u;
    } else {
        c.vpc_attr_buf_size = 131072u; c.vpc_pos_buf_size = p.sysmem_vpc_pos_buf_size;
        c.vpc_bv_pos_buf_size = p.sysmem_vpc_bv_pos_buf_size;
        c.color_cache_fraction = 0u /* FULL */; color_per_ccu = 128u * 1024u;
        // a8xx_gen2: THREE_QUARTER (value 3 on gen2) and 192 KiB; a8xx_gen1: FULL 256 KiB.
        c.depth_cache_fraction = p.gen2 ? 3u : 0u;  depth_per_ccu = p.gen2 ? 192u * 1024u : 256u * 1024u;
    }
    uint32_t off = gmem_bytes;
    off -= num_ccu * c.vpc_bv_pos_buf_size; c.vpc_bv_pos_buf_offset = off;
    off -= num_ccu * c.vpc_attr_buf_size;   c.vpc_attr_buf_offset = off;
    off -= num_ccu * c.vpc_pos_buf_size;    c.vpc_pos_buf_offset = off;
    off -= num_ccu * color_per_ccu;         c.color_ccu_offset = off;
    off -= num_ccu * depth_per_ccu;         c.depth_ccu_offset = off;
    c.usable_gmem_bytes = off;
    return c;
}
static_assert(a8xx_ccu_config(NM_ADRENO840_CHIP_ID, true).usable_gmem_bytes == NM_ADRENO840_GMEM_USABLE_BYTES,
              "A840 GMEM-mode carve-out must match schema / chip.rs");
static_assert(a8xx_ccu_config(NM_ADRENO829_CHIP_ID, true).usable_gmem_bytes == NM_ADRENO829_GMEM_USABLE_BYTES,
              "A829 GMEM-mode carve-out must match schema / chip.rs");
} // namespace nm
