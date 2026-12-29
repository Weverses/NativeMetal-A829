/* SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT */
/* NM0: C ABI of the A8XX instantiation of the templated PM4 emitter (Adreno 830 / 840).
 * Same contract and structs as pm4_a740_cabi.h; NmPm4EmitConfig.chip_id selects A830 vs A840
 * (0 defaults to NM_ADRENO840_CHIP_ID). Live submission only where the chip profile says
 * pm4_backend_ready (A840 after its first device run, M4-lite; A830 stays refused by the ffi route);
 * tests/a8xx_live_route_test.cpp checks the live call (borrowed in-process emit, live config) on the host. */
#ifndef NATIVE_METAL_PM4_A8XX_CABI_H
#define NATIVE_METAL_PM4_A8XX_CABI_H

#include "pm4_a740/pm4_a740_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

NmEmitStatus nm_pm4_a8xx_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a8xx_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a8xx_emit_batch_inprocess_borrowed(const uint8_t *batch_bytes, size_t batch_len,
                                                       uint64_t expected_as_generation,
                                                       const NmPm4EmitConfig *config,
                                                       NmPm4SegmentedResult *out_result);
/* Occlusion queries (upstream #68 contract, NmPm4OqConfig scratch slots) on the A8XX instance. */
NmEmitStatus nm_pm4_a8xx_emit_batch_with_oq(const uint8_t *batch_bytes, size_t batch_len,
                                            uint64_t expected_as_generation,
                                            const NmPm4EmitConfig *config,
                                            const NmPm4OqConfig *oq_config,
                                            NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a8xx_emit_batch_inprocess_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a8xx_emit_batch_inprocess_borrowed_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result);
void nm_pm4_a8xx_release_borrowed(void);
void nm_pm4_a8xx_result_free(NmPm4SegmentedResult *result);
int nm_pm4_a8xx_take_last_failure(char *site_out, size_t site_cap, uint32_t *cmd_index_out,
                                  uint32_t *opcode_out);
const char *nm_pm4_a8xx_last_error_detail(void);
/* The .rd carries RD_CHIP_ID = the chip of the last emit_batch call in this process (A840 by default). */
NmEmitStatus nm_pm4_a8xx_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path);
NmEmitStatus nm_pm4_a8xx_compile_pso_draw_state(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);
void nm_pm4_a8xx_get_fb_guard_stats(NmPm4FbGuardStats *out_stats);
/* Cumulative encoder decisions, not GPU completions; sys_fetch includes
 * every SYSMEM input pass, even ones ineligible for terminal binning. */
typedef struct NmA829TailStats {
    uint64_t valid, selected, binned, sys_fetch;
    uint32_t rejects; /* OR of TailReject reasons for SYSMEM input passes */
} NmA829TailStats;
NmA829TailStats nm_pm4_a8xx_tail_stats(unsigned mrt);

void nm_pm4_a8xx_get_pass_emit_stats(NmPm4PassEmitStats *out_stats);
uint64_t nm_pm4_a8xx_get_msaa_gmem_emitted(void);
/* Passes the Adreno 840 small-pass rule sent to sysmem (they are also counted in sysmem_emitted). */
uint64_t nm_pm4_a8xx_get_a840_small_sysmem(void);
/* GMEM passes the few-draw demote sent to sysmem at the GMEM stage
 * (1..3 draws over >=3 active tiles, scissored or fb-fetch; also counted in
 * sysmem_emitted / fb_sysmem for the fb-fetch clause. 0 with
 * NATIVE_METAL_DISABLE_A840_FEWDRAW_DEMOTE=1). */
uint64_t nm_pm4_a8xx_get_a840_fewdraw_sysmem(void);
/* GMEM passes the static cost-model demote sent to sysmem
 * at the GMEM stage (non-binned replay dearer than sysmem traffic by the
 * 11/10 rule; also counted in sysmem_emitted, and in fb_sysmem for the
 * fb-fetch clause. 0 unless NM_A840_AUTOTUNE_LEARN=1). */
uint64_t nm_pm4_a8xx_get_a840_autotune_learn_sysmem(void);
/* Lifetime HW-VSC outcomes (never reset; readers take deltas):
 * GMEM passes that ran the binning pass, and GMEM passes that replayed
 * without it. */
uint64_t nm_pm4_a8xx_get_hw_vsc_passes(void);
uint64_t nm_pm4_a8xx_get_hw_vsc_nonvsc_gmem(void);
/* Barriers emitted by the Adreno 840 FastSync path (0 with NATIVE_METAL_DISABLE_FAST_SYNC=1 or nm-fast-sync=0). */
uint64_t nm_pm4_a8xx_get_a840_fast_sync_barriers(void);
/* 1 while Adreno 840 barriers take the FastSync path (built in; off with
 * NATIVE_METAL_DISABLE_FAST_SYNC=1 for one process or the boot word nm-fast-sync=0 for every process). */
int nm_pm4_a8xx_a840_fast_sync_enabled(void);
/* Passes the Adreno 840 compositor rule sent to sysmem (also counted in sysmem_emitted; 0 with
 * NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM=1). */
uint64_t nm_pm4_a8xx_get_a840_compositor_sysmem(void);
/* Render passes begun on the Adreno 840 with a UBWC colour or depth target (0 with NATIVE_METAL_DISABLE_UBWC=1). */
uint64_t nm_pm4_a8xx_get_a840_ubwc_passes(void);
/* Sysmem passes begun on the Adreno 840 with hardware LRZ on (0 with NATIVE_METAL_DISABLE_LRZ=1). */
uint64_t nm_pm4_a8xx_get_a840_lrz_passes(void);
/* A829 final input attachment: completed CLEAR producers and read-only LOAD
 * consumers with preserved LRZ. Reset by nm_pm4_a8xx_reset_pass_emit_stats. */
uint64_t nm_pm4_a8xx_get_a829_tail_lrz_seeds(void);
uint64_t nm_pm4_a8xx_get_a829_tail_lrz_reuses(void);
/* GMEM passes on the Adreno 840 whose binning pass filled LRZ (0 with NM_A840_GMEM_LRZ=0), and how many of them had a
 * draw after which LRZ is not written any more (see-through, not all colour written, stencil test: sysmem_3d.cpp). */
uint64_t nm_pm4_a8xx_get_a840_gmem_lrz_passes(void);
uint64_t nm_pm4_a8xx_get_a840_gmem_lrz_stopped(void);
/* The Adreno 840 framebuffer-fetch drain. mode: 0 off (NATIVE_METAL_FB_FETCH_DRAIN=0 or the
 * boot word nm-fbfetch-drain=0), 1 before each sysmem draw whose pipeline reads its attachments (default), 2 before
 * every draw of a sysmem pass with such a pipeline. spm_overlap: NATIVE_METAL_FB_FETCH_SPM=1 (FLUSH_PER_OVERLAP).
 * drained_draws: full standalone drains (excludes A829 NATIVE_METAL_A829_FBD_REUSE=1 barrier reuse);
 * fetch_draws: sysmem draws whose pipeline reads the pass attachments
 * (counted in every mode); passes: sysmem passes with such a pipeline or the raster-order feedback flag.
 * Reset by nm_pm4_a8xx_reset_pass_emit_stats. */
typedef struct NmPm4A840FbFetchDrainStats {
    uint32_t mode;
    uint32_t spm_overlap;
    uint64_t drained_draws;
    uint64_t fetch_draws;
    uint64_t passes;
} NmPm4A840FbFetchDrainStats;
void nm_pm4_a8xx_get_a840_fb_fetch_drain(NmPm4A840FbFetchDrainStats *out_stats);
/* The Adreno 840 sysmem-first rule. mode: 0 off (NATIVE_METAL_A840_SYSMEM_FIRST=0 or the boot
 * word nm-sysmem-first=0), 1 unscissored passes (default), 2 scissored passes too (NATIVE_METAL_A840_SYSMEM_FIRST=2).
 * passes: passes the rule sent to sysmem (also counted in sysmem_emitted; not those the compositor or small-pass rule
 * took first); scissor_gmem: scissored passes the rule would take in mode 2 that kept GMEM (mode 1 only).
 * Reset by nm_pm4_a8xx_reset_pass_emit_stats. */
typedef struct NmPm4A840SysmemFirstStats {
    uint32_t mode;
    uint32_t reserved;
    uint64_t passes;
    uint64_t scissor_gmem;
} NmPm4A840SysmemFirstStats;
void nm_pm4_a8xx_get_a840_sysmem_first(NmPm4A840SysmemFirstStats *out_stats);
/* Census (log only, no demotion): Adreno 840 render passes with no draw, by what they do (clear: some
 * attachment loads with Clear; empty: nothing to clear either) and how they were emitted (GMEM or SYSMEM);
 * gmem_tiles: the active tile count summed over the 0-draw GMEM passes. enabled: 0 with
 * NATIVE_METAL_DISABLE_ZD_CENSUS=1 or the boot word nm-zd-census=0. Reset by nm_pm4_a8xx_reset_pass_emit_stats. */
typedef struct NmPm4A840ZeroDrawStats {
    uint32_t enabled;
    uint32_t reserved;
    uint64_t gmem_clear;
    uint64_t gmem_empty;
    uint64_t sysmem_clear;
    uint64_t sysmem_empty;
    uint64_t gmem_tiles;
} NmPm4A840ZeroDrawStats;
void nm_pm4_a8xx_get_a840_zero_draw(NmPm4A840ZeroDrawStats *out_stats);
/* Sysmem generic clear. enabled records forced-on (NATIVE_METAL_GENERIC_CLEAR=1);
 * A829 may also select it automatically on large passes when unset. hw_clears: attachment aspects (colour / depth / stencil) cleared by
 * BLIT_EVENT_CLEAR in CLEAR_MODE_SYSMEM; fallback_clears: Clear aspects that kept the A2D clear while enabled
 * (format, Depth24Stencil8, or a partial rect off the compression-block grid). Lifetime counters, never reset. */
typedef struct NmPm4GenericClearStats {
    uint32_t enabled;
    uint32_t reserved;
    uint64_t hw_clears;
    uint64_t fallback_clears;
} NmPm4GenericClearStats;
void nm_pm4_a8xx_get_generic_clear_stats(NmPm4GenericClearStats *out_stats);
/* The Adreno 840 binning-pass pipeline state. enabled: NATIVE_METAL_BINVS_STRIP=1 (boot word
 * nm-binvs-strip=1; default 0). compiled: binning SDS segments built by nm_pm4_a8xx_compile_pso_draw_state_binning;
 * bin_sds_binds: pipeline binds in a binning pass that bound the binning SDS; vs_only_binds: those that emitted the
 * binning-pass state inline (no binning SDS). Lifetime counters, never reset. */
typedef struct NmPm4BinvsStats {
    uint32_t enabled;
    uint32_t reserved;
    uint64_t bin_sds_binds;
    uint64_t vs_only_binds;
    uint64_t compiled;
} NmPm4BinvsStats;
void nm_pm4_a8xx_get_binvs_stats(NmPm4BinvsStats *out_stats);
/* Pipeline colour outputs whose attachment the render pass leaves nil. unbound_mrt_enabled:
 * 0 with NATIVE_METAL_UNBOUND_MRT=0 (boot word nm-unbound-mrt=0). unbound_mrt_binds: pipeline binds that emitted at
 * least one such output as "no format"; unbound_mrt_sds_skips: of those, binds whose pre-baked draw-state group was
 * replaced by inline state. bindless_safe_enabled: NATIVE_METAL_BINDLESS_SAFE=1 (boot word nm-bindless-safe=1);
 * bindless_restores: continuation IB1 segments that wrote the pass's graphics bindless bases again; bindless_slots_restored:
 * the bases written in those. Lifetime counters, never reset. */
typedef struct NmPm4T1Stats {
    uint32_t unbound_mrt_enabled;
    uint32_t bindless_safe_enabled;
    uint64_t unbound_mrt_binds;
    uint64_t unbound_mrt_sds_skips;
    uint64_t bindless_restores;
    uint64_t bindless_slots_restored;
} NmPm4T1Stats;
void nm_pm4_a8xx_get_t1_stats(NmPm4T1Stats *out_stats);
/* The binning-pass immutable state (emit_render_pipeline_state_binning_immutable) of a pipeline, the
 * segment the producer uploads right after the full SDS (at the next 4-dword boundary). Refused
 * (NM_EMIT_ERR_UNSUPPORTED_FEATURE) while nm-binvs-strip is off. */
NmEmitStatus nm_pm4_a8xx_compile_pso_draw_state_binning(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);
void nm_pm4_a8xx_reset_pass_emit_stats(void);
void nm_pm4_a8xx_batch_times_arm(uint64_t va);
/* Diagnostics sidecar: same order as profile_take, available on the emitting
 * thread until the next arm. The shared A7xx/A8xx entry ABI stays unchanged. */
typedef struct NmPm4A8xxPassDetail {
    uint32_t setup_slot, barriers_before, barriers_in_pass;
    uint32_t first_pipeline, binds, reads, writes;
    uint32_t fetch_draws, overlap_draws, drains, lrz_draws, lrz_veto;
    uint8_t cs_key[16]; /* existing pipeline cache key, zero when unavailable */
    char cs_name[64];   /* display only; may be truncated */
} NmPm4A8xxPassDetail;

void nm_pm4_a8xx_profile_cs(uint64_t shader_va, const uint8_t *key, const char *name);
const NmPm4A8xxPassDetail *nm_pm4_a8xx_profile_details(uint32_t count);
void nm_pm4_a8xx_profile_arm(uint64_t ts_bo_va, uint32_t max_slots);
uint32_t nm_pm4_a8xx_profile_take(NmPm4PassProfileEntry *out_entries, uint32_t max_entries,
                                  uint32_t *out_total_slots, uint32_t *out_batch_start_slot,
                                  uint32_t *out_batch_end_slot);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_PM4_A8XX_CABI_H */
