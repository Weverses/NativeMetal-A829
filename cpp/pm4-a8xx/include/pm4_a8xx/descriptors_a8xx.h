/* SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT */
/* M3b: gen8 (A830 / A840) bindless descriptors for the NativeMetal front end, and the per-chip routing of
 * every descriptor packer call (`nm_chip_pack_*`: A7XX chips use the pm4-a740 packers).
 *
 *  - samplers, UBOs, SSBO buffers: Elden's pm4-a830 packers (descriptors_a830.cpp, the a8xx_descriptors.xml
 *    layout shared by A830 and A840); the A740 parameter structs have the same fields and enum values.
 *  - textures: texture_words_a8xx.cpp computes the descriptor in the A6XX/A7XX words (format / swizzle / tile mode / pitch alignment /
 *    array pitch / 3D min layer size / BC / depth / YCbCr: everything the front end relies on), then each
 *    field is re-encoded in the A8XX_TEX_MEMOBJ layout (Mesa fd6_view.cc fdl6_view_init / fdl6_buffer_view_init,
 *    `CHIP >= A8XX`). The fdl6 layout math is chip-neutral (fd6_layout.c reads no per-chip property outside
 *    UBWC), so the A740 TILE6_3 / linear layouts are the A8XX ones. The UBWC layout is chip-neutral as well
 *    (one fdl6 layout for a6xx..a8xx; the UBWC version only sets the kernel's mode registers), so a UBWC
 *    descriptor is the A740 one with its flag buffer fields moved to the A8XX words 4, 5 and 8.
 * Same 64-byte slot (16 dwords) as A7XX. */
#ifndef NATIVE_METAL_DESCRIPTORS_A8XX_H
#define NATIVE_METAL_DESCRIPTORS_A8XX_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/descriptors_a740.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Gen8 chips (mirrors schema/rust is_gen8_adreno_chip): A830, A830 (KGSL id), A840. */
static inline int nm_chip_is_gen8(uint32_t chip_id) {
    return chip_id == NM_ADRENO830_CHIP_ID || chip_id == NM_ADRENO830_CHIP_ID_KGSL ||
           nm_chip_is_a8xx_gen2(chip_id);
}

/* Chips whose kernel runs a single FIFO CP ring and therefore default to scheduled-time
 * CAMetalDrawable presentation (the front end combines this with the NATIVE_METAL_SCHEDULED_PRESENT
 * env override; see NativeAdrenoMetalV2.mm): A750 (upstream NativeMetal PR #71, MIT, open; its
 * sheng kernel is single-ring) and A840 (the kernel: one ring, AGXAccelerator.cpp).
 * A740 keeps the post-completion default (its 2-ring preemption can let WindowServer sample an
 * uncompleted client drawable). A830 is deliberately NOT listed: no evidence here that its kernel
 * is single-ring, so it stays post-completion unless the env forces scheduled present on. */
static inline int nm_chip_defaults_to_scheduled_present(uint32_t chip_id) {
    return chip_id == NM_ADRENO750_CHIP_ID || nm_chip_is_a8xx_gen2(chip_id);
}

/* Creation gate for colour textures with a mip chain in UBWC 4.0 on gen8 (NM_A840_UBWC_MIP). Opt-in: every copy and
 * clear into a texture addresses it through a one-level layout (pixels after the level-0 flags only), while the
 * sampler descriptor reads the whole chain (pixels after the flags of every level), so the pixels a copy writes into
 * such a texture are not where the sampler reads them, and copies into a level above 0 are refused. Until copies go
 * through per-level views, mipmapped textures take the linear chain unless asked for: the front end creates them in
 * UBWC only on a gen8 chip with NM_A840_UBWC_MIP set to a value that does not start with '0' (the boot word
 * nm-ubwc-mip=1 is bridged to NM_A840_UBWC_MIP=1 at load). NM_A840_UBWC_MIP=0, or no value, keeps them linear.
 * The layout, emitter and planner read the same variable and act only on textures this gate lets through.
 * env_state: -1 unset (or empty), 0 a value starting with '0', 1 any other value (nm_a840_ubwc_mip_env_state). */
static inline int nm_a840_ubwc_mip_env_state(const char *value) {
    if (!value || value[0] == '\0') return -1;
    return value[0] != '0' ? 1 : 0;
}
static inline int nm_chip_ubwc_mip_create_allowed(uint32_t chip_id, int env_state) {
    return nm_chip_is_gen8(chip_id) && env_state == 1;
}

/* The words of a texture descriptor in the A6XX form, for a texture laid out for these chips (ubwc_a8xx.h). */
NmEmitStatus nm_a8xx_pack_a6xx_texture_words(const NmA740TextureDescParams *params,
                                             const uint8_t swizzle_rgba[4],
                                             float min_lod_clamp,
                                             uint32_t out_dwords[16]);

/* Re-encode such a 64-byte A6XX texture descriptor in the
 * A8XX layout. `buffer_va` is the exact element VA of an A6XX_TEX_BUFFER descriptor (A8XX addresses it
 * directly instead of a 64-byte base + STARTOFFSETTEXELS); ignored for other types. */
NmEmitStatus nm_a8xx_texture_descriptor_from_a6xx(const uint32_t a6xx_dwords[16], uint64_t buffer_va,
                                                  uint32_t out_dwords[16]);

/* A8XX texture descriptor from the A740 parameters (see above). */
NmEmitStatus nm_a8xx_pack_texture_descriptor_ex(const NmA740TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]);
NmEmitStatus nm_a8xx_pack_texture_descriptor(const NmA740TextureDescParams *params, uint32_t out_dwords[16]);

/* The legal empty texture (A8XX layout; the A7XX one is nm_a740_pack_null_texture_descriptor). */
NmEmitStatus nm_a8xx_pack_null_texture_descriptor(uint32_t out_dwords[16]);

/* A8XX sampler / UBO / SSBO descriptors (pm4-a830 packers). */
NmEmitStatus nm_a8xx_pack_sampler_descriptor(const NmA740SamplerDescParams *params, uint32_t out_dwords[16]);
/* NM_A840_BORDER: one 128-byte TPL1 border-colour table entry (pm4-a830 packer). */
NmEmitStatus nm_a8xx_pack_border_color_entry(const float rgba[4], uint32_t out_dwords[32]);
NmEmitStatus nm_a8xx_pack_ubo_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]);
NmEmitStatus nm_a8xx_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]);

/* Turn an A8XX texture descriptor into a GMEM (TILE6_2) read of one tile, as Turnip patches input
 * attachments / A2D GMEM sources for CHIP >= A8XX (tu_cmd_buffer.cc tu_emit_input_attachments,
 * tu_clear_blit.cc): TILE6_2, swap WZYX, 2D, MIN_LINE_OFFSET 0, line offset = tile pitch, no flag buffer,
 * no array slice offset, depth 1, TILE_ALL off, and the address is the raw GMEM offset (no GMEM base on gen8). */
void nm_a8xx_texture_descriptor_patch_gmem_read(uint32_t dwords[16], uint32_t gmem_offset, uint32_t tile_pitch_bytes);

/* A829 sampled colour surfaces allocated with the all-tiled layout. */
static inline int nm_a829_tiled_bc_format(uint16_t fmt) {
    return fmt == NM_FMT_BC4_R_UNORM || fmt == NM_FMT_BC5_RG_UNORM || fmt == NM_FMT_BC7_RGBA_UNORM_SRGB;
}
/* Linear/sRGB views share the parent geometry even when the alternate
 * colour interpretation is not eligible for a new tiled allocation. */
static inline int nm_a829_tiled_mip_format(uint16_t fmt) {
    return nm_a829_tiled_bc_format(fmt) || fmt == NM_FMT_BC7_RGBA_UNORM ||
           fmt == NM_FMT_RGBA8_UNORM || fmt == NM_FMT_RGBA8_UNORM_SRGB;
}
NmEmitStatus nm_a829_pack_tiled_mips(const NmA740TextureDescParams *params, const uint8_t swizzle_rgba[4],
                                     float min_lod_clamp, uint32_t out_dwords[16]);
NmEmitStatus nm_a829_pack_tiled_rgba8(const NmA740TextureDescParams *params, const uint8_t swizzle_rgba[4],
                                       float min_lod_clamp, uint32_t out_dwords[16]);

/* Per-chip routing used by the front end: gen8 chips get the A8XX encodings, every other chip the
 * pm4-a740 packers unchanged. */
static inline NmEmitStatus nm_chip_pack_texture_descriptor_ex(uint32_t chip_id, const NmA740TextureDescParams *params,
                                                              const uint8_t swizzle_rgba[4], float min_lod_clamp,
                                                              uint32_t out_dwords[16]) {
    if (chip_id == NM_ADRENO829_CHIP_ID && params && params->layout == NM_LAYOUT_TILED_6_3) {
        if (params->tex_type == NM_A740_TEX_3D && params->pixel_format == NM_FMT_RGBA8_UNORM)
            return nm_a829_pack_tiled_rgba8(params, swizzle_rgba, min_lod_clamp, out_dwords);
        if (params->tex_type == NM_A740_TEX_2D && params->sample_count == 1 && params->depth_or_layers == 1 &&
            nm_a829_tiled_mip_format(params->pixel_format) &&
            (params->mip_levels > 1 || (params->array_pitch_bytes && params->width < 64))) {
            return nm_a829_pack_tiled_mips(params, swizzle_rgba, min_lod_clamp, out_dwords);
        }
    }
    return nm_chip_is_gen8(chip_id)
        ? nm_a8xx_pack_texture_descriptor_ex(params, swizzle_rgba, min_lod_clamp, out_dwords)
        : nm_a740_pack_texture_descriptor_ex(params, swizzle_rgba, min_lod_clamp, out_dwords);
}
static inline NmEmitStatus nm_chip_pack_texture_descriptor(uint32_t chip_id, const NmA740TextureDescParams *params,
                                                           uint32_t out_dwords[16]) {
    return nm_chip_pack_texture_descriptor_ex(chip_id, params, NULL, 0.0f, out_dwords);
}
static inline NmEmitStatus nm_chip_pack_null_texture_descriptor(uint32_t chip_id, uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id) ? nm_a8xx_pack_null_texture_descriptor(out_dwords)
                                    : nm_a740_pack_null_texture_descriptor(out_dwords);
}
static inline NmEmitStatus nm_chip_pack_sampler_descriptor(uint32_t chip_id, const NmA740SamplerDescParams *params,
                                                           uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id) ? nm_a8xx_pack_sampler_descriptor(params, out_dwords)
                                    : nm_a740_pack_sampler_descriptor(params, out_dwords);
}
static inline NmEmitStatus nm_chip_pack_ubo_descriptor(uint32_t chip_id, uint64_t gpu_va, uint64_t size_bytes,
                                                       uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id) ? nm_a8xx_pack_ubo_descriptor(gpu_va, size_bytes, out_dwords)
                                    : nm_a740_pack_ubo_descriptor(gpu_va, size_bytes, out_dwords);
}
static inline NmEmitStatus nm_chip_pack_buffer_descriptor(uint32_t chip_id, uint64_t gpu_va, uint64_t size_bytes,
                                                          uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id) ? nm_a8xx_pack_buffer_descriptor(gpu_va, size_bytes, out_dwords)
                                    : nm_a740_pack_buffer_descriptor(gpu_va, size_bytes, out_dwords);
}

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_DESCRIPTORS_A8XX_H */
