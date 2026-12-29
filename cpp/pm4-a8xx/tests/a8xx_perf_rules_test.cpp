// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// Host test of the Adreno 840 pass-mode rule, FastSync barriers and LRZ on the live emit route (A8XX instance, live
// config).
//
// Small-pass rule: a 1x pass the planner asked for in GMEM, with fewer than 5 draws and at most 512 x 512 pixels,
// is emitted in sysmem on the A840 and counted (nm_pm4_a8xx_get_a840_small_sysmem). Larger passes, passes with 5
// or more draws, the A830 on the same instance and the A740 on the A7XX instance keep GMEM.
// NATIVE_METAL_A840_SMALL_PASS_PIXELS=0 turns the rule off.
//
// Compositor rule: a 1x colour-only pass the planner asked for in GMEM whose colour targets are all persistent UBWC
// surfaces is emitted in sysmem on the A840, whatever its size and draw count, and counted
// (nm_pm4_a8xx_get_a840_compositor_sysmem); it is checked before the small-pass rule. A pass into a linear target
// keeps its mode. Every pass begun with a UBWC target is counted (nm_pm4_a8xx_get_a840_ubwc_passes).
// NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM=1 turns the rule off; a small UBWC pass then falls to the small-pass
// rule.
//
// Both rules take only a pass that sets no viewport or scissor (upstream's rule: every early sysmem
// rule requires !has_scissor_cmd). A scissored pass (a partial repaint: small, UBWC or both) keeps GMEM in every
// mode, where the scissor-union clip limits its tile work. The other cases set no viewport or scissor.
//
// FastSync (built in, as upstream runs it since its pull request 69): an A840 barrier emits its
// cleans and invalidates back to back and waits once (the UCHE invalidate is followed by CP_WAIT_MEM_WRITES; no CCU
// invalidate follows a wait). The A830 on the same instance, and the A840 with NATIVE_METAL_DISABLE_FAST_SYNC=1
// (also when NATIVE_METAL_ENABLE_FAST_SYNC=1, an earlier opt-in, is set), emit the two-wait sequence (clean, wait,
// invalidate, wait). Checked on a sysmem pass and on a GMEM pass; nm_pm4_a8xx_get_a840_fast_sync_barriers counts and
// nm_pm4_a8xx_a840_fast_sync_enabled says the state.
//
// LRZ: a sysmem pass with a depth target runs with hardware LRZ on the A840, as on the A7XX chips, when the live
// config carries the LRZ scratch and tracker. The LRZ image registers hold the A840's layout (three slices, a
// block of 192 x 128 pixels; the expected numbers are what Mesa's fdl6_lrz_layout_init<A8XX> gives for chip
// 0x44050a31), GRAS_LRZ_BUFFER_SLICE_PITCH is written, the pass clears the LRZ image, its draws enable LRZ test
// and write, and the pass ends with the LRZ cache flush and both control registers at zero. A second pass that
// loads the same depth target reuses the slot without a clear. Counted by nm_pm4_a8xx_get_a840_lrz_passes. A
// depth target whose LRZ image does not fit a tracker slot, a colour-only pass, and the A830 get the stream they
// get without the LRZ config. NATIVE_METAL_DISABLE_LRZ=1 (the upstream switch) gives every chip that stream.
//
// Sysmem clear extent: on the A840 the A2D clears of a sysmem pass cover its render area, not the
// whole target, so a 31 x 29 pass into 64 x 64 targets (nm-gpubench pass_fusion_matrix) leaves the pixels outside
// the render area alone; the pass_fusion_matrix count is modelled from the emitted clear rectangle and draw window.
// The A830 and the A740 keep the whole-target clear. NATIVE_METAL_DISABLE_A840_SYSMEM_CLEAR_AREA=1 turns it off.
// Scissored passes asked for in sysmem (WindowServer's every pass on the A840), linear or UBWC, with
// or without depth, clear the render area too.
//
// GMEM scissor clip (upstream code): a GMEM pass scissored to a corner replays only the tiles that
// touch the scissor on the A840. NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP=1 turns the clip off.
//
// Sysmem-first: an A840 1x pass the planner asked for in GMEM that neither rule above takes, without
// framebuffer fetch, transient colour or memoryless depth, goes to sysmem when it sets no viewport or scissor (mode
// 1, built in), scissored ones too with NATIVE_METAL_A840_SYSMEM_FIRST=2; =0 is the stream without it. Counted by
// nm_pm4_a8xx_get_a840_sysmem_first (passes, and scissored passes it left in GMEM in mode 1).
//
// usage: a8xx_perf_rules_test on|off|comp-off|lrz-off|clear-off|clip-off|fsync-on|fsync-refused|fsync-off|fbd-off|fbd-all
//        |fbd-spm|fbd-ref|fbd-reuse|cost-on|cost-off|first-off|first-2|vsc-on|vsc-off|lrzdir-on|lrzdir-off|perfctr-on|perfctr-off|scoped-on|scoped-off|cleanonly-on|cleanonly-off|fastsub-on|fastsub-off [batch-dir]
//   first-off the caller has set only NATIVE_METAL_A840_SYSMEM_FIRST=0; first-2 only NATIVE_METAL_A840_SYSMEM_FIRST=2
//   (off: the caller has also set NATIVE_METAL_A840_SYSMEM_FIRST=0)
//   batch-dir: the A840 UBWC cases' batches are also written there (<case>.batch), for pm4_batch_to_rd and cffdump
//   on        built-in defaults (no switch in the environment)
//   comp-off  the caller has set only NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM=1
//   lrz-off   the caller has set only NATIVE_METAL_DISABLE_LRZ=1
//   clear-off the caller has set only NATIVE_METAL_DISABLE_A840_SYSMEM_CLEAR_AREA=1
//   clip-off  the caller has set only NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP=1
//   fsync-on  the caller has set only NATIVE_METAL_ENABLE_FAST_SYNC=1 (no effect: A840 barriers wait once)
//   fsync-refused  the caller has set NATIVE_METAL_ENABLE_FAST_SYNC=1 and NATIVE_METAL_DISABLE_FAST_SYNC=1 (two waits)
// fsync-off the caller has set only NATIVE_METAL_DISABLE_FAST_SYNC=1 (the off switch: two waits)
//   off  the caller has set the six off switches; every pass must keep GMEM, every barrier the two-wait sequence,
//        no pass has LRZ, a sysmem pass asked by the planner clears the whole target, every GMEM tile is replayed
//   fbd-off   the caller has set only NATIVE_METAL_FB_FETCH_DRAIN=0
//   fbd-all   the caller has set only NATIVE_METAL_FB_FETCH_DRAIN=2
//   fbd-ref/fbd-reuse   A829 adjacent barrier cases, with NATIVE_METAL_A829_FBD_REUSE 0/unset
//   fbd-spm   the caller has set only NATIVE_METAL_FB_FETCH_SPM=1
//   vsc-on    only the HW VSC case runs, with no NM_A840_VSC in the environment (default on)
//   vsc-off   only the HW VSC case runs, with only NM_A840_VSC=0 set (the 95a61eb gen8 stream)
// narrow-on only the sysmem-first narrowing case runs, with no NM_A840_VSC set (default on)
//   narrow-off only that case runs, with only NM_A840_VSC=0 set (the pre-narrowing gen8 stream)
//   lrzdir-on only the NM_A840_LRZ_DIR cases run, with only NM_A840_LRZ_DIR=1 set (tiling-end flush held)
// ubwc-mip-on only the mipmapped-UBWC cases run, with no NM_A840_UBWC_MIP in the environment
//   ubwc-mip-off only those cases run, with only NM_A840_UBWC_MIP=0 set (the former mips>1 refusal)
//   lrzdir-off only the NM_A840_LRZ_DIR cases run, with no NM_A840_LRZ_DIR in the environment (default off)
//   gmemlrz-on only the NM_P4 GMEM+VSC LRZ cases run, with no NM_A840_GMEM_LRZ in the environment (default on)
// gmemlrz-off only those cases run, with only NM_A840_GMEM_LRZ=0 set (the old GMEM stream)
// fewdraw-on only the few-draw demote cases run, with no switch set (default on)
//   fewdraw-off only those cases run, with only NATIVE_METAL_DISABLE_A840_FEWDRAW_DEMOTE=1 set
// compvsc-on only the UBWC compositor VSC-exception cases run, with no NM_A840_COMPOSITOR_VSC
//        in the environment (default on): a VSC-candidate UBWC pass keeps GMEM and bins
//   compvsc-off only those cases run, with only NM_A840_COMPOSITOR_VSC=0 set (every UBWC candidate
//        keeps the compositor sysmem take, the pre-exception stream)
// learn-on only the cost-model cases run, with only NM_A840_AUTOTUNE_LEARN=1 set
//   learn-off only those cases run, with no NM_A840_AUTOTUNE_LEARN in the environment (default off:
//        every case keeps its pre-learn stream, few-draw/fb-guard demotes unchanged)
//   hazard-on only the N5 hazard SP->SP Fast Path A cases run, with no switch set (default on)
//   hazard-off only those cases run, with only NATIVE_METAL_DISABLE_HAZARD_SP_FAST_SYNC=1 set
//        (the pre-N5 stream for the hazard case; untracked/UBWC unchanged)
//   scoped-on  only the stage-scoped MTLFence / scoped event-signal cases run, with no switch set
//        (default on: adapted from 8a563a8 (A7xx) to A840)
//   scoped-off only those cases run, with only NATIVE_METAL_DISABLE_SCOPED_FENCE_SYNC=1 set
//        (the pre-change full-barrier stream, byte-identical)
//   cleanonly-on only the cache-clean-only barrier cases run, with no switch set (default on:
//        adapted from 06331be (A7xx) to A840)
//   cleanonly-off only those cases run, with only NATIVE_METAL_DISABLE_CACHE_CLEAN_ONLY=1 set
//        (the pre-change full-flush stream, byte-identical)
//   fastsub-on  only the FAST_SUBMIT_END final-close cases run, with no switch set (the trim is
//        conditional on the kernel-full-epilogue emit flag, which the cases set per emit)
//   fastsub-off only those cases run, with only NATIVE_METAL_DISABLE_FAST_SUBMIT_END=1 set
//        (flagged emits keep the full final close, byte-identical to the unflagged stream)
//   present-on  only the present-only batch cases run, with no switch set (A840 short IB1)
//   present-off only those cases run, with only NATIVE_METAL_DISABLE_PRESENT_SHORT=1 set (full preamble)
//   profext-on  only the profiler blit-entry case, with NATIVE_METAL_PROFILE_PASSES_EXT=1 set
//   profext-off only that case, with no switch set (default off: no extra entry or timestamp)
//   ccuguard-on  only the CCU clean-before-invalidate cases, with no switch set
//   ccuguard-off only those cases, with only NATIVE_METAL_DISABLE_CCU_GUARD=1 set (stream before W3)
//   genclear-on  only the hardware generic clear cases, with NATIVE_METAL_GENERIC_CLEAR=1 set
// genclear-off only those cases, with no switch set (default off: the stream without it, A2D clears only)
//   binvs-on    only the binning-pass pipeline state cases, with NATIVE_METAL_BINVS_STRIP=1 set
//   binvs-off   only those cases, with no switch set (default off: the stream without it, inline_args[4] ignored)
//   dsmips      only the depth/stencil textures with mip levels: layout numbers, every level as an attachment (combined
//               and separate stencil, sysmem and GMEM), the sampler descriptor of the chain. Run it once with no switch
//               and once with NATIVE_METAL_A840_SMALL_PASS_PIXELS=0 NATIVE_METAL_A840_SYSMEM_FIRST=0, which keeps the
//               GMEM cases in GMEM
//   copyfmt     only the formats the 2D engine uses for byte-exact copies and for the clear of Depth24Stencil8
//   layered     only the clears, the resolves and the layer distance of a pass with a render target array
//   vstep       only the step rate of a vertex buffer and the conversion of integer formats
//   blinv, blinv-change, blinv-off  only the invalidation of bindless descriptors, with NM_A840_BINDLESS_INVALIDATE unset,
//               =1 and =0
//   b2t         only the upload-versus-sampler address cases of mipmapped colour textures: 77 sizes and formats, each
//               created in the layout the creation gate (nm_chip_ubwc_mip_create_allowed) selects for the A840 with the
//               NM_A840_UBWC_MIP value in the environment (none: linear chain), level 0 uploaded by a buffer-to-texture
//               copy; the 2D engine's destination address must equal the address the sampler descriptor reads. With
//               NM_A840_UBWC_MIP=1 (the UBWC chain) the check is expected to fail; it is a demonstration, not a CI step
// The switches are read once per process, so the states are separate runs.
//
// Framebuffer-fetch drain (lenzhang/UniXNU-xiaomipad8pro Turnip patch 0007, MIT): in an A840 sysmem
// pass whose second pipeline reads colour attachment 0, the drain (CCU_CLEAN_COLOR, CCU_CLEAN_DEPTH,
// CACHE_INVALIDATE7, CCU_RESOLVE_CLEAN, CP_WAIT_MEM_WRITES, CP_WAIT_FOR_IDLE, CP_WAIT_FOR_ME) precedes exactly that
// pipeline's two draws by default, all four draws with NATIVE_METAL_FB_FETCH_DRAIN=2 and none with =0; never in a
// GMEM pass, a pass without a reading pipeline or on the A830. GRAS_SC_CNTL keeps FLUSH_PER_OVERLAP_AND_OVERWRITE
// unless NATIVE_METAL_FB_FETCH_SPM=1 (FLUSH_PER_OVERLAP). Every other mode runs it with the default (mode 1).

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a8xx/mesa_a8xx_regs.hpp"  // packet and event numbers (adreno_pm4.xml.h)
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a8xx/ubwc_a8xx.h"
#include "pm4_a8xx/pm4_a8xx_cabi.h"
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a8xx/descriptors_a8xx.h"

// Defined by the A7XX instance (emitter.cpp); pm4_a740_cabi.h does not declare it.
extern "C" const char *nm_pm4_a740_last_error_detail(void);

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

constexpr uint64_t kAsGen = 7;
constexpr uint64_t kColorVa = 0x0000000110000000ULL;
constexpr uint64_t kDepthVa = 0x0000000114000000ULL;
constexpr uint64_t kLrzVa = 0x0000000119000000ULL;
constexpr uint64_t kVsVa = 0x0000000118000000ULL;
constexpr uint64_t kFsVa = 0x0000000118100000ULL;

NmResourceDescriptor make_res(uint64_t id, uint16_t kind, uint64_t va, uint64_t size, uint16_t fmt = NM_FMT_NONE,
                              uint32_t w = 0, uint32_t h = 0, uint32_t stride = 0) {
    NmResourceDescriptor d{};
    d.token.id = id;
    d.token.generation = 1;
    d.token.kind = kind;
    d.gpu_addr.va = va;
    d.gpu_addr.address_space_generation = kAsGen;
    d.gpu_addr.size_bytes = size;
    d.gpu_addr.align_bytes = 4096;
    d.visibility.coherency_mode = NM_COHERENCY_OWNED_COHERENT;
    d.visibility.cpu_access_mask = 3;
    d.visibility.gpu_access_mask = 3;
    d.layout = NM_LAYOUT_LINEAR;
    d.pixel_format = fmt;
    d.width = w;
    d.height = h;
    d.stride_bytes = stride;
    return d;
}

std::vector<uint8_t> build_batch(const std::vector<NmCommandRecord> &cmds, const std::vector<NmResourceDescriptor> &ress,
                                 const std::vector<NmRelocEntry> &rels, const std::vector<uint8_t> &payload) {
    NmCommandBatchHeader hdr{};
    hdr.magic = NM_COMMAND_BATCH_MAGIC;
    hdr.abi_major = NM_COMMAND_BATCH_ABI_MAJOR;
    hdr.abi_minor = NM_COMMAND_BATCH_ABI_MINOR;
    hdr.header_bytes = sizeof(NmCommandBatchHeader);
    hdr.feature_bits = 1;
    hdr.backend_kind = NM_BACKEND_LINUX_MSM;
    hdr.flags = NM_BATCH_FLAG_RELEASE_NO_SAMPLING | NM_BATCH_FLAG_ALLOW_UBWC;
    hdr.address_space_generation = kAsGen;
    hdr.batch_id = 25;
    hdr.command_count = static_cast<uint32_t>(cmds.size());
    hdr.resource_count = static_cast<uint32_t>(ress.size());
    hdr.reloc_count = static_cast<uint32_t>(rels.size());
    uint32_t off = sizeof(NmCommandBatchHeader);
    hdr.commands_offset = off;
    hdr.commands_bytes = hdr.command_count * static_cast<uint32_t>(sizeof(NmCommandRecord));
    off += hdr.commands_bytes;
    hdr.resources_offset = off;
    hdr.resources_bytes = hdr.resource_count * static_cast<uint32_t>(sizeof(NmResourceDescriptor));
    off += hdr.resources_bytes;
    hdr.relocs_offset = off;
    hdr.relocs_bytes = hdr.reloc_count * static_cast<uint32_t>(sizeof(NmRelocEntry));
    off += hdr.relocs_bytes;
    hdr.fences_offset = off;
    hdr.fences_bytes = 0;
    hdr.payload_offset = off;
    hdr.payload_bytes = static_cast<uint32_t>(payload.size());
    off += hdr.payload_bytes;
    hdr.total_bytes = off;
    std::vector<uint8_t> out(off, 0);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!cmds.empty()) std::memcpy(out.data() + hdr.commands_offset, cmds.data(), hdr.commands_bytes);
    if (!ress.empty()) std::memcpy(out.data() + hdr.resources_offset, ress.data(), hdr.resources_bytes);
    if (!rels.empty()) std::memcpy(out.data() + hdr.relocs_offset, rels.data(), hdr.relocs_bytes);
    if (!payload.empty()) std::memcpy(out.data() + hdr.payload_offset, payload.data(), hdr.payload_bytes);
    const uint32_t crc = nm_command_batch_compute_checksum(out.data(), out.size());
    std::memcpy(out.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    return out;
}

struct Pipe {
    NmRenderPipelinePayload pl{};
    NmRenderPipelineMrtExtPayload mrt{};
    NmRenderPipelineLinkageExtPayload link{};
    NmRenderPipelineExt2Payload ext2{};
};

// A plain blended BGRA8 pipeline (the shape a8xx_pipe_limits_test uses, with a small fragment shader).
Pipe blend_pipe() {
    Pipe p;
    auto &pl = p.pl;
    pl.vs_va = kVsVa;
    pl.vs_constlen_vec4s = 20;
    pl.vs_instrlen = 19;
    pl.vs_full_regs = 15;
    pl.vs_branchstack = 2;
    pl.fs_va = kFsVa;
    pl.fs_constlen_vec4s = 16;
    pl.fs_instrlen = 8;
    pl.fs_full_regs = 8;
    pl.fs_branchstack = 2;
    pl.vpc_stride = 27;
    pl.pos_loc = 22;
    pl.psize_loc = 26;
    pl.num_nonpos_var = 22;
    pl.vs_out_count = 7;
    pl.vfd_vertex_regid = 0;
    pl.vfd_instance_regid = 0xFC;
    pl.ps_ij_persp_pixel_regid = 0;
    const uint32_t out_reg[4] = {0x03240322u, 0x03330331u, 0x0f2d0f35u, 0x00000104u};
    const uint32_t vpc_dst[2] = {0x0c080400u, 0x001a1610u};
    for (int i = 0; i < 4; ++i) pl.vs_out_reg[i] = out_reg[i];
    pl.vs_vpc_dst[0] = vpc_dst[0];
    pl.vs_vpc_dst[1] = vpc_dst[1];
    pl.cull_mode = NM_CULL_NONE;
    pl.front_facing_cw = 1;
    pl.sample_count = 1;
    pl.color_write_mask = 0xF;
    pl.blend_enable = 1;
    pl.src_rgb_factor = NM_BLEND_ONE;
    pl.dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    pl.rgb_blend_op = NM_BLEND_OP_ADD;
    pl.src_alpha_factor = NM_BLEND_ONE;
    pl.dst_alpha_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    pl.alpha_blend_op = NM_BLEND_OP_ADD;
    pl.mrt0_format = NM_FMT_BGRA8_UNORM;
    pl.ps_output_regid = 0x21;
    pl.ps_sysval_regs = 6;
    pl.fs_flags = (1u << 2); // half-precision MRT0 output

    p.mrt.mrt_count = 1;
    p.mrt.fs_depth_regid = 0xFC;
    p.mrt.fs_smask_regid = 0xFC;
    for (auto &m : p.mrt.mrts) m.ps_output_regid = 0xFC;
    p.mrt.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
    p.mrt.mrts[0].color_write_mask = 0xF;
    p.mrt.mrts[0].blend_enable = 1;
    p.mrt.mrts[0].src_rgb_factor = NM_BLEND_ONE;
    p.mrt.mrts[0].dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    p.mrt.mrts[0].rgb_blend_op = NM_BLEND_OP_ADD;
    p.mrt.mrts[0].src_alpha_factor = NM_BLEND_ONE;
    p.mrt.mrts[0].dst_alpha_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    p.mrt.mrts[0].alpha_blend_op = NM_BLEND_OP_ADD;
    p.mrt.mrts[0].ps_output_regid = 0x21;
    p.mrt.mrts[0].ps_output_half = 1;

    auto &lk = p.link;
    lk.flags = NM_LINK_FLAG_HAS_VARMASK;
    lk.sp_out_reg_count = 4;
    lk.sp_vpc_dst_count = 2;
    lk.layer_loc = lk.viewport_loc = lk.primid_loc = lk.viewid_loc = 255;
    lk.fs_fragcoord_compmask = 0x3;
    lk.fs_face_regid = lk.fs_sample_id_regid = lk.fs_sample_mask_in_regid = 0xFC;
    lk.fs_coord_xy_regid = 0x2;
    lk.fs_coord_zw_regid = 0x4;
    lk.fs_stencilref_regid = 0xFC;
    for (auto &r : lk.fs_ij_regid) r = 0xFC;
    lk.fs_ij_regid[0] = 0;
    for (int i = 0; i < 4; ++i) lk.vs_out_reg[i] = out_reg[i];
    lk.vs_vpc_dst[0] = vpc_dst[0];
    lk.vs_vpc_dst[1] = vpc_dst[1];
    lk.vpc_ps_repl_mode[1] = 0x00000900u; // point coord
    lk.varmask[0] = 0x003f3333u;

    p.ext2.clip_dist_03_loc = 255;
    p.ext2.clip_dist_47_loc = 255;
    p.ext2.ext2_flags = NM_EXT2_FLAG_HAS_PSIZE;
    return p;
}

struct Pass {
    uint32_t mode;   // NmRenderMode the planner asked for
    uint32_t w, h;
    uint32_t draws;
    uint32_t load;   // NmLoadAction
    bool ubwc = false; // the colour target is a UBWC surface (flag plane first)
    bool depth = false;      // a stored Depth32Float target (TILED_6_3), cleared to 1.0; opaque draws test LESS and write
    bool depth_load = false; // the depth target is loaded instead of cleared
    uint32_t tw = 0, th = 0; // size of the targets when it differs from the render area w x h (0: w x h)
    uint32_t depth_fmt = NM_FMT_DEPTH32_FLOAT; // depth attachment format when depth is set
    bool depth_ubwc = false;                  // the depth target is a UBWC surface (NM_A840_UBWC_DEPTH shape)
    uint32_t depth_store = NM_STORE_ACTION_STORE; // depth attachment store action (NM_A840_LRZ_DIR cases)
    uint32_t depth_compare_after_first = 0;   // when set, draws after the first test with this compare func
    bool fb_fetch = false;                    // pipeline reads colour attachment 0 (fs_flags mask bit 0)
    uint32_t samples = 1;                     // pass sample count
    bool stencil_test = false;                // the draws test and write stencil
    bool stencil_load = false;                // D24S8: the stencil aspect is loaded instead of cleared
    uint32_t layers = 0, layer_pitch = 0;     // render target array length and the layer distance of the colour target
    uint32_t resolve_pitch = 0;               // layer distance of the resolve target
    bool vertex_buffer = false;               // one vertex buffer with a Float4 attribute
    uint32_t vertex_step = 0;                 // its step: 0 per vertex, n every n instances
    uint32_t vertex_format = NM_VTX_FMT_FLOAT4;
    uint32_t vertex_dst = 0xF04;              // dst_regid of its attribute
    uint32_t color_fmt = NM_FMT_BGRA8_UNORM;  // format of the colour target (4 bytes per pixel)
    bool resolve = false;                     // the colour target is stored and resolved to a 1x target at kResolveVa
    bool own_positions = false;               // the pass has the sample positions below
    uint64_t positions = 0;
    uint32_t masked_samples = 0;              // samples the pipeline never writes
    struct Table {
        uint32_t draw, slot;                  // SET_GRAPHICS_BINDLESS of this slot in front of this draw
        uint64_t va;
    };
    std::vector<Table> tables{};
    bool corners = false, reflected = false;
};
constexpr uint64_t kResolveVa = 0x0000000117000000ULL;

// BEGIN_PASS, BIND_RENDER_PIPELINE, SET_VIEWPORT_SCISSOR (only with `scissor`: viewport w x h, scissor `sc` or, when
// `sc` is null, w x h at 0,0), with a depth target SET_DEPTH_STENCIL_STATE, `draws` x DRAW (triangle strip, 4
// vertices), END_PASS. Without `scissor` the pass sets no viewport or scissor (Metal's defaults: the render area).
struct ScissorRect {
    uint32_t x, y, w, h;
};
std::vector<uint8_t> make_batch(const Pass &k, bool scissor = true, const ScissorRect *sc = nullptr,
                                bool internal_barrier = false, uint32_t internal_src = 0u,
                                uint32_t internal_dst = 0u, uint32_t internal_hints = 0u,
                                bool internal_after_first = false) {
    Pipe p = blend_pipe();
    if (k.depth) { // opaque: a blending draw that writes depth turns LRZ write off for the pass
        p.pl.blend_enable = 0;
        p.mrt.mrts[0].blend_enable = 0;
    }
    if (k.reflected) {
        p.pl.fs_flags |= NM_FS_NO_BINDING_WRITES;
        p.link.flags |= NM_LINK_FLAG_FS_NO_SIDE_EFFECTS;
    }
    if (k.fb_fetch) p.pl.fs_flags |= (1u << 8); // fb-fetch mask: pipeline reads attachment 0
    if (k.samples > 1u) p.pl.sample_count = k.samples;
    p.ext2.masked_samples = k.masked_samples;
    const uint32_t tw = k.tw ? k.tw : k.w, th = k.th ? k.th : k.h;
    uint32_t stride = tw * 4u;
    uint64_t color_bytes = static_cast<uint64_t>(stride) * th;
    uint64_t layer_bytes = color_bytes;
    if (k.layers > 1u) {
        layer_bytes = k.layer_pitch;
        color_bytes = layer_bytes * k.layers;
    }
    if (k.ubwc) {
        NmA8xxUbwcLayout u{};
        CHECK(nm_a8xx_compute_ubwc_layout(tw, th, k.color_fmt, k.samples, 1, 1, &u) == NM_EMIT_OK, "UBWC layout");
        stride = u.pixel_pitch;
        color_bytes = u.total_bo_bytes;
        layer_bytes = u.pixel_layer_size;
    } else if (k.samples > 1u) {
        stride *= k.samples;
        color_bytes = static_cast<uint64_t>(stride) * th;
        layer_bytes = color_bytes;
        if (k.layers > 1u) {
            layer_bytes = k.layer_pitch;
            color_bytes = layer_bytes * k.layers;
        }
    }
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, kColorVa, color_bytes, static_cast<uint16_t>(k.color_fmt), tw, th, stride),
    };
    p.mrt.mrts[0].pixel_format = static_cast<uint16_t>(k.color_fmt);
    if (k.ubwc) {
        ress[0].layout = NM_LAYOUT_UBWC_4;
        ress[0].visibility.capability_flags |= NM_VIS_UBWC_APPROVED_BY_BACKEND;
    }
    NmA740Tiled63Layout dl{};
    NmA8xxUbwcLayout du{};
    const uint16_t depth_fmt = static_cast<uint16_t>(k.depth_fmt);
    if (k.depth) {
        if (k.depth_ubwc) {
            CHECK(nm_a8xx_compute_ubwc_layout(tw, th, depth_fmt, k.samples, 1, 1, &du) == NM_EMIT_OK, "UBWC depth layout");
            ress.push_back(make_res(4, NM_RES_TEXTURE_2D, kDepthVa, du.total_bo_bytes, depth_fmt, tw, th,
                                    du.pixel_pitch));
            ress.back().layout = NM_LAYOUT_UBWC_4;
            ress.back().visibility.capability_flags |= NM_VIS_UBWC_APPROVED_BY_BACKEND;
        } else {
            CHECK(nm_a740_compute_tiled63_layout(tw, th, depth_fmt, k.samples, std::max(k.layers, 1u), &dl) == NM_EMIT_OK,
                  "depth layout");
            ress.push_back(make_res(4, NM_RES_TEXTURE_2D, kDepthVa, dl.total_bo_bytes, depth_fmt, tw, th,
                                    dl.pixel_pitch));
            ress.back().layout = NM_LAYOUT_TILED_6_3;
        }
    }
    const uint32_t resolve_res = static_cast<uint32_t>(ress.size());
    const uint32_t resolve_layer = k.resolve_pitch ? k.resolve_pitch : tw * 4u * th;
    const uint64_t resolve_bytes = static_cast<uint64_t>(resolve_layer) * std::max(k.layers, 1u);
    if (k.resolve) {
        ress.push_back(make_res(6, NM_RES_TEXTURE_2D, kResolveVa, resolve_bytes, static_cast<uint16_t>(k.color_fmt), tw, th,
                                tw * 4u));
    }
    const uint32_t vs_res = static_cast<uint32_t>(ress.size());
    ress.push_back(make_res(2, NM_RES_SHADER_BINARY, kVsVa, 4096));
    ress.push_back(make_res(3, NM_RES_SHADER_BINARY, kFsVa, 4096));
    const uint32_t table_res = static_cast<uint32_t>(ress.size());
    for (size_t i = 0; i < k.tables.size(); ++i) {
        ress.push_back(make_res(10u + static_cast<uint32_t>(i), NM_RES_BUFFER, k.tables[i].va, 4096));
    }
    std::vector<uint8_t> payload;
    auto push = [&](const void *v, size_t n) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + n);
        std::memcpy(payload.data() + off, v, n);
        return off;
    };
    NmRenderPassBeginPayload rp{};
    rp.render_mode = k.mode;
    rp.color_count = 1;
    rp.sample_count = k.samples;
    rp.render_width = k.w;
    rp.render_height = k.h;
    rp.reserved = k.layers;
    rp.colors[0].va = kColorVa;
    rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
    rp.colors[0].width = tw;
    rp.colors[0].height = th;
    rp.colors[0].stride_bytes = stride;
    rp.colors[0].array_pitch_bytes = layer_bytes;
    rp.colors[0].pixel_format = static_cast<uint16_t>(k.color_fmt);
    rp.colors[0].layout = k.ubwc ? NM_LAYOUT_UBWC_4 : NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = k.load;
    rp.colors[0].store_action = k.resolve ? NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE : NM_STORE_ACTION_STORE;
    // A transient colour attachment keeps the A830's sysmem-first rule from moving the pass.
    if (k.stencil_test && k.mode == NM_RENDER_MODE_GMEM) rp.colors[0].store_action = NM_STORE_ACTION_DONT_CARE;
    if (k.samples > 1u) rp.colors[0].sample_count = k.samples;
    if (k.resolve) rp.colors[0].flags |= NM_ATT_FLAG_HAS_RESOLVE_TARGET;
    if (k.depth) {
        rp.has_depth_stencil = 1;
        rp.depth_stencil.va = kDepthVa;
        rp.depth_stencil.size_bytes = k.depth_ubwc ? du.total_bo_bytes : dl.total_bo_bytes;
        rp.depth_stencil.width = tw;
        rp.depth_stencil.height = th;
        rp.depth_stencil.stride_bytes = k.depth_ubwc ? du.pixel_pitch : dl.pixel_pitch;
        rp.depth_stencil.array_pitch_bytes = k.depth_ubwc ? du.pixel_layer_size : dl.layer_size;
        rp.depth_stencil.pixel_format = depth_fmt;
        rp.depth_stencil.layout = k.depth_ubwc ? NM_LAYOUT_UBWC_4 : NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = k.depth_load ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = k.depth_store;
        if (k.samples > 1u) rp.depth_stencil.sample_count = k.samples;
        rp.depth_stencil.clear_value[0] = 0x3F800000u; // 1.0
        if (depth_fmt == NM_FMT_DEPTH24_STENCIL8 && (!k.depth_load || k.stencil_test)) {
            const uint32_t s_load = k.stencil_load ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
            rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                ((s_load & NM_ATT_FLAG_STENCIL_LOAD_MASK) << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                ((static_cast<uint32_t>(NM_STORE_ACTION_STORE) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                 << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
            rp.stencil_clear_value = 0x5Au;
        }
    }
    const uint32_t rp_off = push(&rp, sizeof(rp));
    if (k.resolve) {
        NmRenderPassAttachmentDesc to = rp.colors[0];
        to.va = kResolveVa;
        to.flags = 0u;
        to.stride_bytes = tw * 4u;
        to.size_bytes = resolve_bytes;
        to.array_pitch_bytes = resolve_layer;
        to.sample_count = 1u;
        to.load_action = NM_LOAD_ACTION_DONT_CARE;
        to.store_action = NM_STORE_ACTION_STORE;
        push(&to, sizeof(to));
    }
    if (k.own_positions) push(&k.positions, sizeof(k.positions));
    const uint32_t rp_bytes = static_cast<uint32_t>(payload.size()) - rp_off;
    const uint32_t pipe_off = push(&p.pl, sizeof(p.pl));
    push(&p.mrt, sizeof(p.mrt));
    push(&p.link, sizeof(p.link));
    push(&p.ext2, sizeof(p.ext2));
    const uint32_t pipe_bytes = static_cast<uint32_t>(payload.size()) - pipe_off;
    NmViewportScissorPayload vp{};
    vp.width = static_cast<float>(k.w);
    vp.height = static_cast<float>(k.h);
    vp.zfar = 1.0f;
    vp.scissor_x = sc ? sc->x : 0u;
    vp.scissor_y = sc ? sc->y : 0u;
    vp.scissor_w = sc ? sc->w : k.w;
    vp.scissor_h = sc ? sc->h : k.h;
    vp.viewport_count = 1;
    vp.guardband_horz = 511;
    vp.guardband_vert = 511;
    const uint32_t vp_off = push(&vp, sizeof(vp));
    NmDepthStencilPayload dss{};
    dss.depth_test_enable = 1;
    dss.depth_write_enable = 1;
    dss.depth_compare_func = NM_COMPARE_LESS;
    if (k.stencil_test) {
        dss.stencil_enable = 1;
        dss.stencil_front_word = (1u << 16) | NM_COMPARE_EQUAL | (2u << 8); // replace on pass
        dss.stencil_back_word = dss.stencil_front_word;
        dss.stencil_read_write_mask = 0x3C3CA5A5u;
        dss.stencil_ref = 0x5A5Au;
    }
    const uint32_t dss_off = k.depth ? push(&dss, sizeof(dss)) : 0u;
    NmDepthStencilPayload dss2 = dss;
    dss2.depth_compare_func = k.depth_compare_after_first;
    const uint32_t dss2_off = (k.depth && k.depth_compare_after_first) ? push(&dss2, sizeof(dss2)) : 0u;
    NmVertexInputPayload vi{};
    vi.binding_count = 1;
    vi.attr_count = 1;
    vi.bindings[0] = {kFsVa, 256, 16, k.vertex_step};
    vi.attrs[0] = {0, 4, k.vertex_format, k.vertex_dst};
    const uint32_t vi_off = k.vertex_buffer ? push(&vi, sizeof(vi)) : 0u;

    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BEGIN_PASS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 0;
        c.resource_count = 1u + (k.depth ? 1u : 0u) + (k.resolve ? 1u : 0u);
        c.payload_offset = rp_off;
        c.payload_bytes = rp_bytes;
        c.inline_args[0] = 1;
        c.inline_args[1] = 1;
        if (k.own_positions) c.inline_args[2] |= NM_BEGIN_PASS_FLAG_SAMPLE_POSITIONS;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{0, 0, 0, kColorVa, 2, 0});
        if (k.depth) rels.push_back(NmRelocEntry{0, 1, 0, kDepthVa, 2, 0});
        if (k.resolve) rels.push_back(NmRelocEntry{0, resolve_res, 0, kResolveVa, 2, 0});
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = vs_res;
        c.resource_count = 2;
        c.payload_offset = pipe_off;
        c.payload_bytes = pipe_bytes;
        const uint32_t bind_ci = static_cast<uint32_t>(cmds.size());
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{bind_ci, vs_res, 0, kVsVa, 4, 0});
        rels.push_back(NmRelocEntry{bind_ci, vs_res + 1u, 0, kFsVa, 4, 0});
    }
    if (scissor) {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = vp_off;
        c.payload_bytes = sizeof(vp);
        cmds.push_back(c);
    }
    if (k.depth) {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = dss_off;
        c.payload_bytes = sizeof(dss);
        cmds.push_back(c);
    }
    if (k.vertex_buffer) {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_VERTEX_BUFFERS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = vi_off;
        c.payload_bytes = sizeof(vi);
        cmds.push_back(c);
    }
    auto push_internal_barrier = [&]() {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BARRIER;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                  NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
        c.pass_id = 1;
        c.inline_args[0] = internal_src;
        c.inline_args[1] = internal_dst;
        c.inline_args[2] = internal_hints;
        cmds.push_back(c);
    };
    for (uint32_t d = 0; d < k.draws; ++d) {
        if (k.corners) {
            vp.scissor_x = (d & 1u) ? k.w - 64u : 0u;
            vp.scissor_y = (d & 2u) ? k.h - 64u : 0u;
            vp.scissor_w = vp.scissor_h = 64u;
            NmCommandRecord change{};
            change.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
            change.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            change.pass_id = 1;
            change.payload_offset = push(&vp, sizeof(vp));
            change.payload_bytes = sizeof(vp);
            cmds.push_back(change);
        }
        if (d == 1u && dss2_off) {
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.payload_offset = dss2_off;
            c.payload_bytes = sizeof(dss2);
            cmds.push_back(c);
        }
        for (size_t i = 0; i < k.tables.size(); ++i) {
            if (k.tables[i].draw != d) continue;
            const uint32_t res = table_res + static_cast<uint32_t>(i);
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = res;
            c.resource_count = 1;
            c.inline_args[0] = k.tables[i].slot;
            c.inline_args[1] = k.tables[i].va;
            rels.push_back(NmRelocEntry{static_cast<uint32_t>(cmds.size()), res, 0, k.tables[i].va, 1, 0});
            cmds.push_back(c);
        }
        NmCommandRecord c{};
        c.opcode = NM_CMD_DRAW_PRIMITIVES;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.inline_args[0] = NM_PRIM_TRIANGLE_STRIP;
        c.inline_args[1] = 0ULL | (4ULL << 32);
        c.inline_args[2] = 1ULL;
        cmds.push_back(c);
        if (internal_barrier && internal_after_first && d == 0u) push_internal_barrier();
    }
    if (internal_barrier && !internal_after_first) {
        // Item 2 test shape: a stage-less barrier inside the pass, after the draws. It cleans
        // every dirty domain, so at END_PASS the dirty model reads zero and the pass-end
        // barrier is provably redundant (with the refinement on).
        push_internal_barrier();
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_END_PASS;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.pass_id = 1;
        c.inline_args[0] = 1;
        cmds.push_back(c);
    }
    return build_batch(cmds, ress, rels, payload);
}

NmPm4EmitConfig live_cfg(uint32_t chip) {
    NmPm4EmitConfig cfg{};
    cfg.max_dwords_per_ib = 1000000u; // rust/native-metal-v2-ffi DESKTOP_MAX_*
    cfg.max_bo_refs_per_ib = 65536u;
    cfg.max_relocs_per_ib = 1048576u;
    cfg.max_segments = 128u;
    cfg.chip_id = chip;
    cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
    return cfg;
}

// The LRZ part of the live config, as native-metal-v2-ffi builds it: a scratch BO cut into four tracker slots.
struct LrzScratch {
    static constexpr uint32_t kSlots = 4u;
    uint32_t bytes;
    NmPm4LrzTracker tracker{};
    explicit LrzScratch(uint32_t scratch_bytes) : bytes(scratch_bytes) {
        tracker.slot_bytes = (bytes / kSlots) & ~0xFFFu;
        for (uint32_t i = 0; i < kSlots; ++i) {
            tracker.slots[i].lrz_buf_va = kLrzVa + static_cast<uint64_t>(i) * tracker.slot_bytes;
        }
    }
};

// Emits one batch on the instance of `chip`; the IB1 words are copied out before the borrowed result is released.
NmEmitStatus emit(uint32_t chip, bool gen8, const std::vector<uint8_t> &b, std::vector<uint32_t> *words,
                  LrzScratch *lrz = nullptr, std::vector<uint32_t> *tile_words = nullptr) {
    NmPm4EmitConfig cfg = live_cfg(chip);
    if (lrz) {
        cfg.lrz_scratch_va = kLrzVa;
        cfg.lrz_scratch_bytes = lrz->bytes;
        cfg.lrz_tracker = &lrz->tracker;
    }
    NmPm4SegmentedResult r{};
    const NmEmitStatus st = gen8 ? nm_pm4_a8xx_emit_batch_inprocess_borrowed(b.data(), b.size(), kAsGen, &cfg, &r)
                                 : nm_pm4_a740_emit_batch_inprocess_borrowed(b.data(), b.size(), kAsGen, &cfg, &r);
    if (words && st == NM_EMIT_OK && r.words) words->assign(r.words, r.words + r.word_count);
    if (tile_words && st == NM_EMIT_OK && r.ib2_words) tile_words->assign(r.ib2_words, r.ib2_words + r.ib2_word_count);
    if (gen8) nm_pm4_a8xx_release_borrowed(); else nm_pm4_a740_release_borrowed();
    return st;
}

struct ModeCase {
    const char *name;
    uint32_t chip;
    bool gen8;
    Pass pass;
    bool small_when_on;
    bool comp_when_on = false;       // taken by the compositor rule with the defaults
    bool small_when_comp_off = false; // with only the compositor switch set, the small-pass rule takes it
    bool scissored = false;           // the pass sets a viewport and scissor (a partial repaint): never an A840 rule's
};

// on: no switch set. comp_off: only NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM=1 is set. sf_mode: the sysmem-first
// mode of this run (1 built in, 0 with NATIVE_METAL_A840_SYSMEM_FIRST=0 or in "off", 2 with =2): an
// A840 pass neither rule above takes goes to sysmem by it, unscissored in mode 1, every one in mode 2.
void test_pass_mode_rules(bool on, bool comp_off, uint32_t sf_mode, const char *batch_dir) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID, kA740 = 0x43050a01u;
    const ModeCase cases[] = {
        {"A840 256x256 1 draw load", kA840, true, {NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD}, true},
        {"A840 256x256 0 draws clear", kA840, true, {NM_RENDER_MODE_GMEM, 256, 256, 0, NM_LOAD_ACTION_CLEAR}, true},
        {"A840 512x512 4 draws load", kA840, true, {NM_RENDER_MODE_GMEM, 512, 512, 4, NM_LOAD_ACTION_LOAD}, true},
        {"A840 512x512 5 draws load", kA840, true, {NM_RENDER_MODE_GMEM, 512, 512, 5, NM_LOAD_ACTION_LOAD}, false},
        {"A840 528x512 1 draw load", kA840, true, {NM_RENDER_MODE_GMEM, 528, 512, 1, NM_LOAD_ACTION_LOAD}, false},
        {"A840 1024x768 1 draw clear", kA840, true, {NM_RENDER_MODE_GMEM, 1024, 768, 1, NM_LOAD_ACTION_CLEAR}, false},
        {"A830 256x256 1 draw load", kA830, true, {NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD}, false},
        {"A740 256x256 1 draw load", kA740, false, {NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD}, false},
        {"A840 UBWC 3392x2400 9 draws", kA840, true, {NM_RENDER_MODE_GMEM, 3392, 2400, 9, NM_LOAD_ACTION_LOAD, true},
         false, true, false},
        {"A840 UBWC 1024x768 1 clear", kA840, true, {NM_RENDER_MODE_GMEM, 1024, 768, 1, NM_LOAD_ACTION_CLEAR, true},
         false, true, false},
        {"A840 UBWC 256x256 1 draw", kA840, true, {NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD, true},
         false, true, true},
        {"A840 linear 3392x2400 9 draws", kA840, true, {NM_RENDER_MODE_GMEM, 3392, 2400, 9, NM_LOAD_ACTION_LOAD},
         false},
        // A740 linear (upstream bd92010 sends multi-tile persistent UBWC passes on the A7XX to sysmem).
        {"A740 linear 1024x768 9 draws", kA740, false, {NM_RENDER_MODE_GMEM, 1024, 768, 9, NM_LOAD_ACTION_LOAD},
         false},
        // Scissored passes (SET_VIEWPORT_SCISSOR in the pass): upstream's rule, both A840 rules leave them in GMEM.
        {"A840 256x256 1 draw scissored", kA840, true, {NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD},
         false, false, false, true},
        {"A840 512x512 4 draws scissored", kA840, true, {NM_RENDER_MODE_GMEM, 512, 512, 4, NM_LOAD_ACTION_LOAD},
         false, false, false, true},
        {"A840 UBWC 256x256 scissored", kA840, true, {NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD, true},
         false, false, false, true},
        {"A840 UBWC 1024x768 scissored", kA840, true, {NM_RENDER_MODE_GMEM, 1024, 768, 1, NM_LOAD_ACTION_CLEAR, true},
         false, false, false, true},
        {"A840 UBWC 3392x2400 scissored", kA840, true, {NM_RENDER_MODE_GMEM, 3392, 2400, 9, NM_LOAD_ACTION_LOAD, true},
         false, false, false, true},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        nm_pm4_a740_reset_pass_emit_stats();
        const std::vector<uint8_t> batch = make_batch(k.pass, k.scissored);
        const NmEmitStatus st = emit(k.chip, k.gen8, batch, nullptr);
        CHECK(st == NM_EMIT_OK, "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        if (batch_dir && k.pass.ubwc && k.chip == kA840) {
            const std::string path = std::string(batch_dir) + "/ubwc_" + std::to_string(k.pass.w) + "x" +
                                     std::to_string(k.pass.h) + ".batch";
            std::FILE *f = std::fopen(path.c_str(), "wb");
            CHECK(f && std::fwrite(batch.data(), 1, batch.size(), f) == batch.size(), "write %s", path.c_str());
            if (f) std::fclose(f);
        }
        NmPm4PassEmitStats ps{};
        if (k.gen8) nm_pm4_a8xx_get_pass_emit_stats(&ps); else nm_pm4_a740_get_pass_emit_stats(&ps);
        const uint64_t small = nm_pm4_a8xx_get_a840_small_sysmem();
        const uint64_t comp = nm_pm4_a8xx_get_a840_compositor_sysmem();
        const uint64_t ubwc = nm_pm4_a8xx_get_a840_ubwc_passes();
        const bool want_comp = on && k.comp_when_on;
        const bool want_small = (on && k.small_when_on) || (comp_off && (k.small_when_on || k.small_when_comp_off));
        const bool first_cand = k.chip == kA840 && sf_mode != 0u && !want_comp && !want_small;
        const bool want_first = first_cand && (!k.scissored || sf_mode == 2u);
        const bool want_scis = first_cand && k.scissored && sf_mode == 1u;
        const bool want_sysmem = want_comp || want_small || want_first;
        const bool want_ubwc = k.pass.ubwc && k.chip == kA840;
        NmPm4A840SysmemFirstStats sf{};
        nm_pm4_a8xx_get_a840_sysmem_first(&sf);
        CHECK(ps.gmem_emitted == (want_sysmem ? 0u : 1u) && ps.sysmem_emitted == (want_sysmem ? 1u : 0u) &&
                  small == (want_small ? 1u : 0u) && comp == (want_comp ? 1u : 0u) && ubwc == (want_ubwc ? 1u : 0u) &&
                  sf.mode == sf_mode && sf.passes == (want_first ? 1u : 0u) && sf.scissor_gmem == (want_scis ? 1u : 0u),
              "%s: gmem=%llu sysmem=%llu a840_small=%llu a840_comp=%llu a840_ubwc=%llu sysmem_first mode=%u passes=%llu "
              "scissor_gmem=%llu, want %s (mode %u)", k.name,
              static_cast<unsigned long long>(ps.gmem_emitted), static_cast<unsigned long long>(ps.sysmem_emitted),
              static_cast<unsigned long long>(small), static_cast<unsigned long long>(comp),
              static_cast<unsigned long long>(ubwc), sf.mode, static_cast<unsigned long long>(sf.passes),
              static_cast<unsigned long long>(sf.scissor_gmem),
              want_comp ? "sysmem by the compositor rule" : want_small ? "sysmem by the small-pass rule"
              : want_first ? "sysmem by the sysmem-first rule" : "GMEM", sf_mode);
        std::printf("%-30s gmem=%llu sysmem=%llu a840_small=%llu a840_comp=%llu a840_ubwc=%llu first=%llu scis=%llu\n",
                    k.name, static_cast<unsigned long long>(ps.gmem_emitted),
                    static_cast<unsigned long long>(ps.sysmem_emitted), static_cast<unsigned long long>(small),
                    static_cast<unsigned long long>(comp), static_cast<unsigned long long>(ubwc),
                    static_cast<unsigned long long>(sf.passes), static_cast<unsigned long long>(sf.scissor_gmem));
    }
}

// One entry per type-7 packet of an IB1 stream: the opcode, and for CP_EVENT_WRITE7 the event.
struct Op {
    uint32_t opcode;
    uint32_t event;
};

std::vector<Op> decode_pkt7(const std::vector<uint32_t> &words) {
    std::vector<Op> ops;
    for (size_t i = 0; i < words.size();) {
        const uint32_t w = words[i];
        if ((w >> 28) == 7u) {
            const uint32_t count = w & 0x7FFFu;
            Op op{(w >> 16) & 0x7Fu, 0u};
            if (op.opcode == CP_EVENT_WRITE7 && count > 0u && i + 1u < words.size()) {
                op.event = (words[i + 1u] & CP_EVENT_WRITE7_0_EVENT__MASK) >> CP_EVENT_WRITE7_0_EVENT__SHIFT;
            }
            ops.push_back(op);
            i += 1u + count;
        } else if ((w >> 28) == 4u) {
            i += 1u + (w & 0x7Fu);
        } else {
            i += 1u;
        }
    }
    return ops;
}

void test_fast_sync(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID;
    CHECK(nm_pm4_a8xx_a840_fast_sync_enabled() == (on ? 1 : 0), "nm_pm4_a8xx_a840_fast_sync_enabled()=%d, want %d",
          nm_pm4_a8xx_a840_fast_sync_enabled(), on ? 1 : 0);
    struct {
        const char *name;
        uint32_t chip;
        Pass pass;
    } const cases[] = {
        {"A840 sysmem 256x256", kA840, {NM_RENDER_MODE_SYSMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD}},
        {"A840 GMEM 1024x768", kA840, {NM_RENDER_MODE_GMEM, 1024, 768, 5, NM_LOAD_ACTION_CLEAR}},
        {"A830 sysmem 256x256", kA830, {NM_RENDER_MODE_SYSMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD}},
        {"A830 GMEM 1024x768", kA830, {NM_RENDER_MODE_GMEM, 1024, 768, 5, NM_LOAD_ACTION_CLEAR}},
        // Sysmem colour+depth CLEAR pass (exercises the gen8 FastSync clear syncs).
        {"A840 sysmem clear CD", kA840, {NM_RENDER_MODE_SYSMEM, 256, 256, 1, NM_LOAD_ACTION_CLEAR, false, true}},
    };
    const char *fs_env = std::getenv("NM_A840_FASTSYNC");
    const bool fastsync_new =
        on && !(fs_env && fs_env[0] == '0'); // per-domain refinement, A840 cases only below
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(k.chip, true, make_batch(k.pass), &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        const std::vector<Op> ops = decode_pkt7(words);
        unsigned one_wait = 0, two_wait = 0, wfi = 0;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].opcode == CP_WAIT_FOR_IDLE) ++wfi;
            // One wait: the UCHE invalidate, then (after the blit cache clean, if any) CP_WAIT_MEM_WRITES.
            if (ops[i].opcode == CP_EVENT_WRITE7 && ops[i].event == CACHE_INVALIDATE7) {
                size_t j = i + 1u;
                if (j < ops.size() && ops[j].opcode == CP_EVENT_WRITE7 && ops[j].event == CCU_RESOLVE_CLEAN) ++j;
                if (j < ops.size() && ops[j].opcode == CP_WAIT_MEM_WRITES) ++one_wait;
            }
            // Two waits: CP_WAIT_MEM_WRITES, CP_WAIT_FOR_IDLE, then the CCU colour invalidate.
            if (ops[i].opcode == CP_WAIT_FOR_IDLE && i > 0u && ops[i - 1u].opcode == CP_WAIT_MEM_WRITES &&
                i + 1u < ops.size() && ops[i + 1u].opcode == CP_EVENT_WRITE7 &&
                ops[i + 1u].event == CCU_INVALIDATE_COLOR) {
                ++two_wait;
            }
        }
        const uint64_t counted = nm_pm4_a8xx_get_a840_fast_sync_barriers();
        const bool fast = on && k.chip == kA840;
        CHECK(fast ? (one_wait >= 1u && two_wait == 0u && counted >= 1u)
                   : (one_wait == 0u && two_wait >= 1u && counted == 0u),
              "%s: one-wait barriers=%u two-wait barriers=%u counted=%llu, want %s", k.name, one_wait, two_wait,
              static_cast<unsigned long long>(counted), fast ? "FastSync" : "the two-wait sequence");
        std::printf("%-28s words=%u wait_for_idle=%u one-wait=%u two-wait=%u a840_fsync=%llu\n", k.name,
                    static_cast<unsigned>(words.size()), wfi, one_wait, two_wait,
                    static_cast<unsigned long long>(counted));
        if (fastsync_new && k.chip == kA840 && std::strcmp(k.name, "A840 sysmem clear CD") == 0) {
            // Item 1 clear sync slice: a CCU_CLEAN_COLOR whose run to the next CP_WAIT_FOR_IDLE
            // holds CCU_INVALIDATE_COLOR (and the depth pair) with no CACHE_CLEAN /
            // CACHE_INVALIDATE7 in between — the Turnip sysmem clear shape.
            bool slice = false;
            for (size_t i = 0; i < ops.size() && !slice; ++i) {
                if (ops[i].opcode != CP_EVENT_WRITE7 || ops[i].event != CCU_CLEAN_COLOR) continue;
                bool inv_color = false, inv_depth = false, cache_ev = false;
                for (size_t j = i + 1u; j < ops.size(); ++j) {
                    if (ops[j].opcode == CP_WAIT_FOR_IDLE) break;
                    if (ops[j].opcode != CP_EVENT_WRITE7) continue;
                    if (ops[j].event == CCU_INVALIDATE_COLOR) inv_color = true;
                    if (ops[j].event == CCU_INVALIDATE_DEPTH) inv_depth = true;
                    if (ops[j].event == CACHE_CLEAN || ops[j].event == CACHE_INVALIDATE7) cache_ev = true;
                }
                slice = inv_color && inv_depth && !cache_ev;
            }
            // Pre-DS-clear sync: a CCU_CLEAN_DEPTH + CCU_INVALIDATE_DEPTH pair before the DS A2D
            // clear's CP_BLIT, i.e. such a pair ending in CP_WAIT_FOR_IDLE exists in the stream.
            bool pre_ds = false;
            for (size_t i = 0; i + 2u < ops.size() && !pre_ds; ++i) {
                pre_ds = ops[i].opcode == CP_EVENT_WRITE7 && ops[i].event == CCU_CLEAN_DEPTH &&
                         ops[i + 1u].opcode == CP_EVENT_WRITE7 && ops[i + 1u].event == CCU_INVALIDATE_DEPTH &&
                         ops[i + 2u].opcode == CP_WAIT_FOR_IDLE;
            }
            CHECK(slice, "%s: no Turnip-shape clear-sync slice (clean colour + inv colour/depth, no cache events, one WFI)",
                  k.name);
            CHECK(pre_ds, "%s: no pre-DS-clear sync pair (CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH, WFI)", k.name);
        }
        if (!fastsync_new && k.chip == kA840 && std::strcmp(k.name, "A840 sysmem clear CD") == 0) {
            // NM_A840_FASTSYNC=0 / FastSync off: the pre-P3 full barrier after the clears must
            // still carry CACHE_INVALIDATE7 (the stream the switch-off run diffs byte-identical).
            bool has_uche_inv = false;
            for (const Op &op : ops) {
                if (op.opcode == CP_EVENT_WRITE7 && op.event == CACHE_INVALIDATE7) has_uche_inv = true;
            }
            CHECK(has_uche_inv, "%s: switch-off stream lost the full-barrier CACHE_INVALIDATE7", k.name);
        }
    }
    // Item 1 stage-aware barriers on the A840: COLOR->COLOR is Fast Path B (WFI only, zero CCU
    // invalidate, zero CACHE_CLEAN) and COLOR->FRAGMENT gets per-domain treatment (no CCU
    // invalidate, no UCHE clean). With NM_A840_FASTSYNC=0 (or FastSync off) COLOR->COLOR emits
    // the full cleans and invalidates. Differential vs an empty batch, whose preamble/restore
    // barrier events are the constant background both sides share.
    {
        struct EvCounts {
            int inv_color = 0, inv_depth = 0, cache_clean = 0, wfi = 0;
        };
        auto emit_counts = [&](const std::vector<NmCommandRecord> &cmds, EvCounts &out) {
            const std::vector<uint8_t> batch = build_batch(cmds, {}, {}, std::vector<uint8_t>{0});
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(kA840, true, batch, &words);
            CHECK(st == NM_EMIT_OK && !words.empty(), "stage barriers: emit rc=%d [%s]", static_cast<int>(st),
                  nm_pm4_a8xx_last_error_detail());
            for (const Op &op : decode_pkt7(words)) {
                if (op.opcode == CP_WAIT_FOR_IDLE) ++out.wfi;
                if (op.opcode != CP_EVENT_WRITE7) continue;
                if (op.event == CCU_INVALIDATE_COLOR) ++out.inv_color;
                if (op.event == CCU_INVALIDATE_DEPTH) ++out.inv_depth;
                if (op.event == CACHE_CLEAN) ++out.cache_clean;
            }
        };
        auto barrier_cmd = [](uint32_t src, uint32_t dst) {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BARRIER;
            c.flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            c.inline_args[0] = src;
            c.inline_args[1] = dst;
            c.inline_args[2] = 0;
            return c;
        };
        // Reference: a stage-less (0,0) barrier batch carries the same preamble/restore
        // background plus one full barrier. The stage-aware batches must come in strictly
        // under it on CCU invalidates when the refinement is on, and match it when off.
        EvCounts full{};
        emit_counts({barrier_cmd(0u, 0u)}, full);
        const struct {
            const char *name;
            uint32_t src, dst;
        } pairs[] = {
            {"COLOR->COLOR (FastPathB)", NM_STAGE_COLOR_OUTPUT, NM_STAGE_COLOR_OUTPUT},
            {"COLOR->FRAGMENT", NM_STAGE_COLOR_OUTPUT, NM_STAGE_FRAGMENT},
        };
        for (const auto &pr : pairs) {
            EvCounts got{};
            emit_counts({barrier_cmd(pr.src, pr.dst)}, got);
            const int d_inv_c = got.inv_color - full.inv_color, d_inv_d = got.inv_depth - full.inv_depth,
                      d_clean = got.cache_clean - full.cache_clean;
            if (fastsync_new) {
                CHECK(d_inv_c < 0 && d_inv_d < 0 && d_clean <= 0 && got.wfi >= 1,
                      "stage barriers %s: want fewer CCU inv than the stage-less barrier (d_inv_color=%d "
                      "d_inv_depth=%d d_cache_clean=%d wfi=%d)",
                      pr.name, d_inv_c, d_inv_d, d_clean, got.wfi);
            } else if (pr.dst == NM_STAGE_COLOR_OUTPUT) {
                CHECK(d_inv_c >= 0,
                      "stage barriers %s: switch-off stream must keep the full CCU_INVALIDATE_COLOR (delta %d)",
                      pr.name, d_inv_c);
            }
            std::printf("%-28s d_inv_color=%d d_inv_depth=%d d_cache_clean=%d wfi=%d\n", pr.name, d_inv_c, d_inv_d,
                        d_clean, got.wfi);
        }
    }
    // Item 2: pass-end barrier skip only when nothing is dirty. Shape: a 1-draw LOAD sysmem
    // pass with a stage-less NM_CMD_BARRIER after the draw. The internal barrier cleans every
    // dirty domain, so at END_PASS the dirty model reads zero and the pass-end barrier is
    // redundant: with the refinement on the stream carries exactly one CCU_CLEAN_COLOR (the
    // internal barrier; the segment-close restore also finds nothing dirty). A plain
    // zero-draw pass does NOT
    // reach the proven state: sysmem pass begin's LRZ EVENT_WRITE7 marks the gen8 dirty model
    // ALL (measured dirty=0x3f at every pass end) — see the commit message.
    {
        const Pass p{NM_RENDER_MODE_SYSMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD};
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(kA840, true, make_batch(p, true, nullptr, true), &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "pass-end skip: emit rc=%d [%s]", static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        unsigned cc = 0;
        for (const Op &op : decode_pkt7(words)) {
            if (op.opcode == CP_EVENT_WRITE7 && op.event == CCU_CLEAN_COLOR) ++cc;
        }
        // Both ways cc==1: with the refinement the pass-end barrier is skipped outright; with
        // NM_A840_FASTSYNC=0 the stage-blind barrier coalesces against the internal barrier's
        // flushed/invalidated state and emits nothing. The switch-off byte-identity proof is
        // the chain .rd diff (hosttest run), not this count.
        CHECK(cc == 1u, "pass-end skip: internally-cleaned pass must not re-clean at pass end (cc=%u)", cc);
        std::printf("%-28s cc_clean_total=%u\n", "A840 pass-end skip", cc);
    }
}

// N5 (upstream 0c9f0bf, gen8): hazard-tracked SP->SP barriers take Fast Path A (WFI +
// CP_CCHE_INVALIDATE only) even while an unrelated RT has NM_DIRTY_CCU_* set, preserving
// the dirty CCU for the RT's own later barrier. Shape: a 2-draw sysmem pass (draw 1 dirties
// CCU/UCHE) with the barrier under test between the draws; only the packets between the two
// draw packets are counted, so pass-begin/pass-end barriers cancel out.
// hazard-on (default): hints=1 hazard barrier -> Fast Path A slice; hints=1|32 untracked
// -> full clean slice (CCU_CLEAN_COLOR + CACHE_CLEAN); hints=1|2 UBWC -> no fast path
// (gen8 conservative, no allow_a740_ubwc_uche). hazard-off
// (NATIVE_METAL_DISABLE_HAZARD_SP_FAST_SYNC=1): the hazard case keeps the full slice;
// untracked/UBWC unchanged. With NM_A840_FASTSYNC=0 the refinement (and Fast Path A) is
// off in both modes, as before N5.
void test_hazard_sp_fast_sync(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    const char *fs_env = std::getenv("NM_A840_FASTSYNC");
    const bool fastsync_new = !(fs_env && fs_env[0] == '0');
    const bool fast = on && fastsync_new;
    struct Slice {
        int cche = 0, cache_clean = 0, inv7 = 0, ccu_clean_color = 0;
    };
    auto slice_counts = [&](const std::vector<uint8_t> &batch, Slice &out) {
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(kA840, true, batch, &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "hazard slice: emit rc=%d [%s]", static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        const std::vector<Op> ops = decode_pkt7(words);
        size_t d0 = ops.size(), d1 = ops.size();
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].opcode != CP_DRAW_INDX_OFFSET && ops[i].opcode != CP_DRAW_AUTO &&
                ops[i].opcode != CP_DRAW_INDIRECT_MULTI) continue;
            if (d0 == ops.size()) d0 = i;
            else { d1 = i; break; }
        }
        CHECK(d1 != ops.size(), "hazard slice: want two draw packets in the stream");
        if (d1 == ops.size()) return;
        for (size_t j = d0 + 1u; j < d1; ++j) {
            if (ops[j].opcode == static_cast<uint32_t>(CP_CCHE_INVALIDATE)) ++out.cche;
            if (ops[j].opcode != CP_EVENT_WRITE7) continue;
            if (ops[j].event == CACHE_CLEAN) ++out.cache_clean;
            if (ops[j].event == CACHE_INVALIDATE7) ++out.inv7;
            if (ops[j].event == CCU_CLEAN_COLOR) ++out.ccu_clean_color;
        }
    };
    const Pass p{NM_RENDER_MODE_SYSMEM, 256, 256, 2, NM_LOAD_ACTION_LOAD};
    struct Case {
        const char *name;
        uint32_t hints;
        int kind; // 0 = Fast Path A, 1 = full (hazard stages, no CCU clean due to stages_exclude), 2 = untracked full (CCU clean forced)
    };
    const Case cases[] = {
        {"hazard SP->SP hints=1", 1u, fast ? 0 : 1},
        {"untracked SP->SP hints=1|32", 1u | 32u, 2},
        {"hazard UBWC hints=1|2", 1u | 2u, 1},
    };
    for (const auto &k : cases) {
        const std::vector<uint8_t> batch = make_batch(p, true, nullptr, true, NM_STAGE_COMPUTE,
                                                      NM_STAGE_COMPUTE, k.hints, true);
        Slice s{};
        slice_counts(batch, s);
        if (k.kind == 0) {
            CHECK(s.cche == 1 && s.cache_clean == 0 && s.inv7 == 0 && s.ccu_clean_color == 0,
                  "%s: want Fast Path A slice only (cche=%d cache_clean=%d inv7=%d ccu_clean_color=%d)",
                  k.name, s.cche, s.cache_clean, s.inv7, s.ccu_clean_color);
        } else if (k.kind == 1) {
            CHECK(s.cche == 0 && s.cache_clean >= 1,
                  "%s: want no fast path, full UCHE clean (cche=%d cache_clean=%d inv7=%d ccu_clean_color=%d)",
                  k.name, s.cche, s.cache_clean, s.inv7, s.ccu_clean_color);
        } else {
            CHECK(s.cche == 0 && s.cache_clean >= 1 && s.ccu_clean_color >= 1,
                  "%s: want full clean incl. CCU (cche=%d cache_clean=%d inv7=%d ccu_clean_color=%d)",
                  k.name, s.cche, s.cache_clean, s.inv7, s.ccu_clean_color);
        }
        std::printf("%-28s cche=%d cache_clean=%d inv7=%d ccu_clean_color=%d\n", k.name, s.cche,
                    s.cache_clean, s.inv7, s.ccu_clean_color);
    }
}

// Stage-scoped MTLFence sync + scoped event-signal, adapted from 8a563a8 (A7xx) to A840
// (upstream UniXNU/NativeMetal 8a563a8, MIT at the per-commit sha). Shape: bind compute,
// dispatch, fence/event, dispatch; only the slice between the two CP_EXEC_CS packets (or up
// to CP_MEM_WRITE for the event case) is counted, so preamble/close barriers cancel out.
// scoped-on (default): the A840 scoped COMPUTE fence (hints=1|2|32 untracked) cleans the dirty
// CCU/UCHE domains (gen8 CACHE_CLEAN 0x31, CCU_CLEAN_COLOR/DEPTH) but emits no CCU_INVALIDATE_*;
// the A840 event signal is flush-only (no CACHE_INVALIDATE7/CCU_INVALIDATE_* before CP_MEM_WRITE).
// scoped-off (NATIVE_METAL_DISABLE_SCOPED_FENCE_SYNC=1): every case keeps the pre-change full
// barrier. The A830 event signal and an untagged fence keep the full barrier in both modes
// (the flush-only gate is the A840 per-domain path only; with NM_A840_FASTSYNC=0 or
// NATIVE_METAL_DISABLE_FAST_SYNC=1 the A840 cases also stay full, by the same gate).
void test_scoped_fence(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    const char *fs_env = std::getenv("NM_A840_FASTSYNC");
    const bool fastsync_new = !(fs_env && fs_env[0] == '0');
    const char *fd_env = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
    const bool fastsync_disabled_env = fd_env && fd_env[0] != '\0' && fd_env[0] != '0';
    const bool scoped = on && fastsync_new && !fastsync_disabled_env;
    struct Slice {
        int cache_clean = 0, flush7 = 0, inv7 = 0, ccu_clean_color = 0, ccu_inv = 0, mem_write = 0;
    };
    const uint64_t kShaderVa = 0x000000011a000000ULL;
    const uint64_t kEventVa = 0x000000011a100000ULL;
    std::vector<NmResourceDescriptor> ress = {
        make_res(21, NM_RES_SHADER_BINARY, kShaderVa, 4096),
        make_res(22, NM_RES_BUFFER, kEventVa, 4096),
    };
    NmCommandRecord bind{};
    bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
    bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    bind.resource_start = 0;
    bind.resource_count = 1;
    bind.inline_args[0] = kShaderVa;
    bind.inline_args[1] = 2;
    bind.inline_args[2] = 4;
    bind.inline_args[3] = 0;
    bind.inline_args[4] = 1;
    NmCommandRecord disp{};
    disp.opcode = NM_CMD_DISPATCH_COMPUTE;
    disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    disp.inline_args[0] = 1ULL | (1ULL << 32);
    disp.inline_args[1] = 1ULL;
    disp.inline_args[2] = 8ULL | (8ULL << 32);
    disp.inline_args[3] = 1ULL;
    auto slice_counts = [&](uint32_t chip, const std::vector<NmCommandRecord> &extra, bool event_case,
                            Slice &out) {
        std::vector<NmCommandRecord> cmds{bind, disp};
        std::vector<NmRelocEntry> rels{{0, 0, 0, kShaderVa, 4, 0}};
        for (auto &c : extra) {
            if (event_case && c.opcode == NM_CMD_SIGNAL_FENCE) {
                rels.push_back(NmRelocEntry{static_cast<uint32_t>(cmds.size()), 1, 0, kEventVa, 2, 0});
            }
            cmds.push_back(c);
        }
        cmds.push_back(disp);
        const std::vector<uint8_t> batch = build_batch(cmds, ress, rels, {});
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(chip, true, batch, &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "scoped fence: emit rc=%d [%s]", static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        const std::vector<Op> ops = decode_pkt7(words);
        size_t d0 = ops.size(), d1 = ops.size();
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].opcode != CP_EXEC_CS) continue;
            if (d0 == ops.size()) d0 = i;
            else { d1 = i; break; }
        }
        CHECK(d0 != ops.size(), "scoped fence: want a dispatch in the stream");
        size_t end = (d1 == ops.size()) ? ops.size() : d1;
        if (event_case) {
            end = ops.size();
            for (size_t i = d0 + 1u; i < ops.size(); ++i) {
                if (ops[i].opcode == CP_MEM_WRITE) { end = i; break; }
            }
            CHECK(end != ops.size(), "scoped fence: want CP_MEM_WRITE in the stream");
        }
        for (size_t j = d0 + 1u; j < end; ++j) {
            if (ops[j].opcode == CP_MEM_WRITE) ++out.mem_write;
            if (ops[j].opcode != CP_EVENT_WRITE7) continue;
            if (ops[j].event == CACHE_CLEAN) ++out.cache_clean;
            if (ops[j].event == CACHE_FLUSH7) ++out.flush7;
            if (ops[j].event == CACHE_INVALIDATE7) ++out.inv7;
            if (ops[j].event == CCU_CLEAN_COLOR) ++out.ccu_clean_color;
            if (ops[j].event == CCU_INVALIDATE_COLOR || ops[j].event == CCU_INVALIDATE_DEPTH) ++out.ccu_inv;
        }
    };
    auto scoped_fence_cmd = [](bool signal) {
        NmCommandRecord c{};
        c.opcode = signal ? NM_CMD_SIGNAL_FENCE : NM_CMD_WAIT_FENCE;
        c.inline_args[1] = static_cast<uint64_t>(NM_STAGE_COMPUTE) |
                           (static_cast<uint64_t>(NM_STAGE_COMPUTE) << 32u);
        c.inline_args[2] = 1ULL | 2ULL | 32ULL;
        return c;
    };
    // 1. Scoped COMPUTE fence: on -> cleans, no CCU invalidate; off -> full barrier.
    {
        Slice s{};
        slice_counts(kA840, {scoped_fence_cmd(true), scoped_fence_cmd(false)}, false, s);
        CHECK(s.flush7 == 0, "scoped fence A840: gen8 must never emit CACHE_FLUSH7 (flush7=%d)", s.flush7);
        if (scoped) {
            CHECK(s.cache_clean >= 1 && s.ccu_clean_color >= 1 && s.ccu_inv == 0,
                  "scoped fence A840 on: want dirty-domain cleans, no CCU invalidate "
                  "(cache_clean=%d ccu_clean_color=%d ccu_inv=%d inv7=%d)",
                  s.cache_clean, s.ccu_clean_color, s.ccu_inv, s.inv7);
        } else {
            CHECK(s.ccu_inv >= 1,
                  "scoped fence A840 off: want full barrier with CCU invalidate (ccu_inv=%d cache_clean=%d)",
                  s.ccu_inv, s.cache_clean);
        }
        std::printf("scoped fence A840 scoped=%d cache_clean=%d ccu_clean_color=%d ccu_inv=%d inv7=%d\n",
                    scoped ? 1 : 0, s.cache_clean, s.ccu_clean_color, s.ccu_inv, s.inv7);
    }
    // 2. Event signal: A840 flush-only on, full off.
    {
        NmCommandRecord sig{};
        sig.opcode = NM_CMD_SIGNAL_FENCE;
        sig.resource_start = 1;
        sig.resource_count = 1;
        sig.inline_args[0] = kEventVa;
        sig.inline_args[1] = 7ULL;
        Slice s{};
        slice_counts(kA840, {sig}, true, s);
        CHECK(s.flush7 == 0, "event A840: gen8 must never emit CACHE_FLUSH7 (flush7=%d)", s.flush7);
        if (scoped) {
            CHECK(s.cache_clean >= 1 && s.ccu_clean_color >= 1 && s.inv7 == 0 && s.ccu_inv == 0,
                  "event A840 on: want flush-only slice (cache_clean=%d ccu_clean_color=%d inv7=%d ccu_inv=%d)",
                  s.cache_clean, s.ccu_clean_color, s.inv7, s.ccu_inv);
        } else {
            CHECK(s.inv7 >= 1 && s.ccu_inv >= 1,
                  "event A840 off: want full barrier (inv7=%d ccu_inv=%d)", s.inv7, s.ccu_inv);
        }
        std::printf("event A840 scoped=%d cache_clean=%d inv7=%d ccu_inv=%d\n", scoped ? 1 : 0,
                    s.cache_clean, s.inv7, s.ccu_inv);
    }
    // 3. Event signal on the A830: full barrier in both modes (flush-only is A840-gated).
    {
        NmCommandRecord sig{};
        sig.opcode = NM_CMD_SIGNAL_FENCE;
        sig.resource_start = 1;
        sig.resource_count = 1;
        sig.inline_args[0] = kEventVa;
        sig.inline_args[1] = 7ULL;
        Slice s{};
        slice_counts(NM_ADRENO830_CHIP_ID, {sig}, true, s);
        CHECK(s.inv7 >= 1 && s.ccu_inv >= 1 && s.flush7 == 0,
              "event A830: want full barrier in both modes (inv7=%d ccu_inv=%d flush7=%d)",
              s.inv7, s.ccu_inv, s.flush7);
    }
    // 4. Untagged fence: full barrier in both modes.
    {
        NmCommandRecord sig{};
        sig.opcode = NM_CMD_SIGNAL_FENCE;
        NmCommandRecord wait{};
        wait.opcode = NM_CMD_WAIT_FENCE;
        Slice s{};
        slice_counts(kA840, {sig, wait}, false, s);
        CHECK(s.ccu_inv >= 1, "untagged fence A840: want full barrier (ccu_inv=%d)", s.ccu_inv);
    }
}

// Cache-clean-only barriers, adapted from 06331be (A7xx) to A840 (upstream UniXNU/NativeMetal
// 06331be, squashed in e82098e; MIT at the per-commit sha). Compute shape: bind, dispatch,
// [full barrier], dispatch, barrier under test, dispatch; only the slice after the second
// dispatch is counted on the A840 (after the full barrier a bare dispatch leaves only
// NM_DIRTY_UCHE_WRITE outstanding in the gen8 dirty model, so the clean-only predicate
// proves; right after bind+dispatch the model reads NM_DIRTY_ALL and it must not).
// cleanonly-on (default): the INDIRECT_READ-tagged (bit 4) and the TOP_OF_PIPE buffer
// barriers emit CACHE_CLEAN with no CACHE_INVALIDATE7/CP_CCHE_INVALIDATE; a tagged
// COMPUTE->COMPUTE barrier no longer takes Fast Path A. A UBWC (bit 1) or texture
// (bit 0) hint, a CCU-dirty draw shape and the A830 all keep the full flush+invalidate.
// cleanonly-off (NATIVE_METAL_DISABLE_CACHE_CLEAN_ONLY=1): every case keeps the
// pre-change stream (byte-identity is proven by the baseline harness diff, not counts).
void test_cache_clean_only(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    const char *fs_env = std::getenv("NM_A840_FASTSYNC");
    const bool fastsync_new = !(fs_env && fs_env[0] == '0');
    const char *fd_env = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
    const bool fastsync_disabled_env = fd_env && fd_env[0] != '\0' && fd_env[0] != '0';
    const bool clean_only = on && fastsync_new && !fastsync_disabled_env;
    struct Slice {
        int cache_clean = 0, flush7 = 0, inv7 = 0, cche = 0;
    };
    const uint64_t kShaderVa = 0x000000011a000000ULL;
    std::vector<NmResourceDescriptor> ress = {make_res(21, NM_RES_SHADER_BINARY, kShaderVa, 4096)};
    NmCommandRecord bind{};
    bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
    bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    bind.resource_start = 0;
    bind.resource_count = 1;
    bind.inline_args[0] = kShaderVa;
    bind.inline_args[1] = 2;
    bind.inline_args[2] = 4;
    bind.inline_args[4] = 1;
    NmCommandRecord disp{};
    disp.opcode = NM_CMD_DISPATCH_COMPUTE;
    disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    disp.inline_args[0] = 1ULL | (1ULL << 32);
    disp.inline_args[1] = 1ULL;
    disp.inline_args[2] = 8ULL | (8ULL << 32);
    disp.inline_args[3] = 1ULL;
    auto bar = [](uint64_t src, uint64_t dst, uint64_t hints) {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BARRIER;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                  NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
        c.inline_args[0] = src;
        c.inline_args[1] = dst;
        c.inline_args[2] = hints;
        return c;
    };
    const std::vector<NmRelocEntry> rels{{0, 0, 0, kShaderVa, 4, 0}};
    // Count packets between CP_EXEC_CS #exec_idx and the next one (or the end if none).
    auto exec_slice = [&](uint32_t chip, const std::vector<NmCommandRecord> &cmds, size_t exec_idx,
                          Slice &out) {
        const std::vector<uint8_t> batch = build_batch(cmds, ress, rels, {});
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(chip, true, batch, &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "clean-only: emit rc=%d [%s]",
              static_cast<int>(st), nm_pm4_a8xx_last_error_detail());
        const std::vector<Op> ops = decode_pkt7(words);
        std::vector<size_t> execs;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].opcode == CP_EXEC_CS) execs.push_back(i);
        }
        CHECK(execs.size() > exec_idx + 1u, "clean-only: want dispatch packets in the stream");
        if (execs.size() <= exec_idx + 1u) return;
        for (size_t j = execs[exec_idx] + 1u; j < execs[exec_idx + 1u]; ++j) {
            if (ops[j].opcode == static_cast<uint32_t>(CP_CCHE_INVALIDATE)) ++out.cche;
            if (ops[j].opcode != CP_EVENT_WRITE7) continue;
            if (ops[j].event == CACHE_CLEAN) ++out.cache_clean;
            if (ops[j].event == CACHE_FLUSH7) ++out.flush7;
            if (ops[j].event == CACHE_INVALIDATE7) ++out.inv7;
        }
    };
    struct CompCase {
        const char *name;
        NmCommandRecord barrier;
        bool after_full;
        int kind; // 0 = clean-only on A840, 1 = full always, 2 = Fast Path A off / clean-only on
    };
    const NmCommandRecord fullbar = bar(0, 0, 0);
    const CompCase cases[] = {
        {"indirect bit4", bar(NM_STAGE_COMPUTE, NM_STAGE_TOP_OF_PIPE, 4u | 16u), true, 0},
        {"general TOP buffer", bar(NM_STAGE_COMPUTE, NM_STAGE_TOP_OF_PIPE, 4u), true, 0},
        {"ubwc hint", bar(NM_STAGE_COMPUTE, NM_STAGE_TOP_OF_PIPE, 4u | 16u | 2u), true, 1},
        {"texture hint", bar(NM_STAGE_COMPUTE, NM_STAGE_TOP_OF_PIPE, 1u | 16u), true, 1},
        {"indirect COMPUTE dst", bar(NM_STAGE_COMPUTE, NM_STAGE_COMPUTE, 4u | 16u), true, 2},
        {"indirect no full barrier (dirty ALL)", bar(NM_STAGE_COMPUTE, NM_STAGE_TOP_OF_PIPE, 4u | 16u), false, 1},
    };
    for (const auto &k : cases) {
        std::vector<NmCommandRecord> cmds{bind, disp};
        if (k.after_full) {
            cmds.push_back(fullbar);
            cmds.push_back(disp);
        }
        cmds.push_back(k.barrier);
        cmds.push_back(disp);
        Slice s{};
        exec_slice(kA840, cmds, k.after_full ? 1u : 0u, s);
        CHECK(s.flush7 == 0, "%s A840: gen8 must never emit CACHE_FLUSH7 (flush7=%d)", k.name, s.flush7);
        if (k.kind == 0) {
            if (clean_only) {
                CHECK(s.cache_clean >= 1 && s.inv7 == 0 && s.cche == 0,
                      "%s A840 on: want CACHE_CLEAN only (clean=%d inv7=%d cche=%d)", k.name,
                      s.cache_clean, s.inv7, s.cche);
            } else {
                CHECK(s.cache_clean >= 1 && s.inv7 >= 1,
                      "%s A840 off: want full clean+invalidate (clean=%d inv7=%d cche=%d)", k.name,
                      s.cache_clean, s.inv7, s.cche);
            }
        } else if (k.kind == 1) {
            CHECK(s.cache_clean >= 1 && s.inv7 >= 1,
                  "%s A840: want full clean+invalidate in both modes (clean=%d inv7=%d cche=%d)",
                  k.name, s.cache_clean, s.inv7, s.cche);
        } else {
            if (clean_only) {
                CHECK(s.cache_clean >= 1 && s.inv7 == 0 && s.cche == 0,
                      "%s A840 on: want clean-only, no Fast Path A (clean=%d inv7=%d cche=%d)",
                      k.name, s.cache_clean, s.inv7, s.cche);
            } else {
                CHECK(s.cche >= 1 && s.inv7 == 0,
                      "%s A840 off: want pre-change Fast Path A (clean=%d inv7=%d cche=%d)", k.name,
                      s.cache_clean, s.inv7, s.cche);
            }
        }
        std::printf("%-38s clean=%d flush7=%d inv7=%d cche=%d\n", k.name, s.cache_clean, s.flush7,
                    s.inv7, s.cche);
    }
    // The A830 (gen8 D-path, no per-domain FastSync): the tagged barrier keeps the full
    // invalidate in both modes.
    {
        std::vector<NmCommandRecord> cmds{bind, disp, fullbar, disp,
                                          bar(NM_STAGE_COMPUTE, NM_STAGE_TOP_OF_PIPE, 4u | 16u), disp};
        Slice s{};
        exec_slice(NM_ADRENO830_CHIP_ID, cmds, 1u, s);
        CHECK(s.cache_clean >= 1 && s.inv7 >= 1 && s.flush7 == 0,
              "indirect A830: want full barrier in both modes (clean=%d inv7=%d flush7=%d)",
              s.cache_clean, s.inv7, s.flush7);
        std::printf("%-38s clean=%d flush7=%d inv7=%d cche=%d\n", "indirect A830", s.cache_clean,
                    s.flush7, s.inv7, s.cche);
    }
    // CCU-dirty shape (2-draw sysmem pass, tagged barrier between the draws): the gen8
    // dirty model reads NM_DIRTY_ALL after a draw, so the predicate cannot prove
    // writeback-only and the full invalidate stays in both modes.
    {
        const Pass p{NM_RENDER_MODE_SYSMEM, 256, 256, 2, NM_LOAD_ACTION_LOAD};
        const std::vector<uint8_t> batch =
            make_batch(p, true, nullptr, true, NM_STAGE_COMPUTE, NM_STAGE_TOP_OF_PIPE, 4u | 16u, true);
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(kA840, true, batch, &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "clean-only draw shape: emit rc=%d [%s]",
              static_cast<int>(st), nm_pm4_a8xx_last_error_detail());
        const std::vector<Op> ops = decode_pkt7(words);
        size_t d0 = ops.size(), d1 = ops.size();
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].opcode != CP_DRAW_INDX_OFFSET && ops[i].opcode != CP_DRAW_AUTO &&
                ops[i].opcode != CP_DRAW_INDIRECT_MULTI) continue;
            if (d0 == ops.size()) d0 = i;
            else { d1 = i; break; }
        }
        CHECK(d1 != ops.size(), "clean-only draw shape: want two draw packets");
        Slice s{};
        if (d1 != ops.size()) {
            for (size_t j = d0 + 1u; j < d1; ++j) {
                if (ops[j].opcode == static_cast<uint32_t>(CP_CCHE_INVALIDATE)) ++s.cche;
                if (ops[j].opcode != CP_EVENT_WRITE7) continue;
                if (ops[j].event == CACHE_CLEAN) ++s.cache_clean;
                if (ops[j].event == CACHE_FLUSH7) ++s.flush7;
                if (ops[j].event == CACHE_INVALIDATE7) ++s.inv7;
            }
        }
        CHECK(s.cache_clean >= 1 && s.inv7 >= 1 && s.flush7 == 0,
              "indirect CCU-dirty A840: want full barrier in both modes (clean=%d inv7=%d flush7=%d)",
              s.cache_clean, s.inv7, s.flush7);
        std::printf("%-38s clean=%d flush7=%d inv7=%d cche=%d\n", "indirect CCU-dirty (draw)",
                    s.cache_clean, s.flush7, s.inv7, s.cche);
    }
}

// FAST_SUBMIT_END final-segment close, adapted from 8a563a8 (A7xx) to A840 (upstream
// UniXNU/NativeMetal emit_a740_submit_end_sync, squashed in e82098e; MIT at the per-commit
// sha). The trim is conditional on the kernel advertising NM_ABI_FLAG_KERNEL_FULL_EPILOGUE
// (AGXAbiParams.flags bit 512), mirrored here per emit as NM_PM4_EMIT_FLAG_KERNEL_FULL_EPILOGUE:
// with it set (and the A840 per-domain path active) the final close emits only the dirty
// CCU/blit cleans + drains and zero UCHE CACHE_CLEAN (the kernel epilogue owns it); with it
// clear the stream is the pre-change full close. Compute shapes, counted after the last
// CP_EXEC_CS (nothing but the final close follows a trailing dispatch): bind+dispatch leaves
// the gen8 dirty model at NM_DIRTY_ALL, so every CCU/blit clean is owed and kept; after a
// full barrier a bare dispatch leaves only UCHE outstanding (pure compute: zero packets).
// fastsub-on (default): flagged A840 emits trim, unflagged keep the full close, the A830
// keeps the full close even flagged. fastsub-off (NATIVE_METAL_DISABLE_FAST_SUBMIT_END=1):
// flagged emits are byte-identical to unflagged ones.
void test_fast_submit_end(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    const char *fs_env = std::getenv("NM_A840_FASTSYNC");
    const bool fastsync_new = !(fs_env && fs_env[0] == '0');
    const char *fd_env = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
    const bool fastsync_disabled_env = fd_env && fd_env[0] != '\0' && fd_env[0] != '0';
    const char *fe_env = std::getenv("NATIVE_METAL_DISABLE_FAST_SUBMIT_END");
    const bool fast_submit_end_disabled_env = fe_env && fe_env[0] != '\0' && fe_env[0] != '0';
    const bool trim = on && fastsync_new && !fastsync_disabled_env && !fast_submit_end_disabled_env;
    struct Tail {
        int ops = 0, cache_clean = 0, flush7 = 0, inv7 = 0, ccu_clean_color = 0, ccu_clean_depth = 0,
            resolve_clean = 0, ccu_inv = 0, wmw = 0, wfi = 0;
    };
    const uint64_t kShaderVa = 0x000000011a000000ULL;
    std::vector<NmResourceDescriptor> ress = {make_res(21, NM_RES_SHADER_BINARY, kShaderVa, 4096)};
    NmCommandRecord bind{};
    bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
    bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    bind.resource_start = 0;
    bind.resource_count = 1;
    bind.inline_args[0] = kShaderVa;
    bind.inline_args[1] = 2;
    bind.inline_args[2] = 4;
    bind.inline_args[3] = 0;
    bind.inline_args[4] = 1;
    NmCommandRecord disp{};
    disp.opcode = NM_CMD_DISPATCH_COMPUTE;
    disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    disp.inline_args[0] = 1ULL | (1ULL << 32);
    disp.inline_args[1] = 1ULL;
    disp.inline_args[2] = 8ULL | (8ULL << 32);
    disp.inline_args[3] = 1ULL;
    NmCommandRecord fullbar{};
    fullbar.opcode = NM_CMD_BARRIER;
    fullbar.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                    NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
    const std::vector<NmRelocEntry> rels{{0, 0, 0, kShaderVa, 4, 0}};
    auto emit_ep = [&](uint32_t chip, const std::vector<NmCommandRecord> &cmds, bool kernel_full,
                       std::vector<uint32_t> &words) {
        NmPm4EmitConfig cfg = live_cfg(chip);
        if (kernel_full) cfg.flags |= NM_PM4_EMIT_FLAG_KERNEL_FULL_EPILOGUE;
        NmPm4SegmentedResult r{};
        const std::vector<uint8_t> batch = build_batch(cmds, ress, rels, {});
        const NmEmitStatus st =
            nm_pm4_a8xx_emit_batch_inprocess_borrowed(batch.data(), batch.size(), kAsGen, &cfg, &r);
        CHECK(st == NM_EMIT_OK && r.words, "fast-submit-end: emit rc=%d [%s]", static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        if (r.words) words.assign(r.words, r.words + r.word_count);
        nm_pm4_a8xx_release_borrowed();
        return st;
    };
    auto tail_counts = [&](const std::vector<uint32_t> &words, Tail &out) {
        const std::vector<Op> ops = decode_pkt7(words);
        int last_exec = -1;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].opcode == CP_EXEC_CS) last_exec = static_cast<int>(i);
        }
        CHECK(last_exec >= 0, "fast-submit-end: want a dispatch in the stream");
        if (last_exec < 0) return;
        for (size_t j = static_cast<size_t>(last_exec) + 1u; j < ops.size(); ++j) {
            ++out.ops;
            if (ops[j].opcode == CP_WAIT_MEM_WRITES) ++out.wmw;
            if (ops[j].opcode == CP_WAIT_FOR_IDLE) ++out.wfi;
            if (ops[j].opcode != CP_EVENT_WRITE7) continue;
            if (ops[j].event == CACHE_CLEAN) ++out.cache_clean;
            if (ops[j].event == CACHE_FLUSH7) ++out.flush7;
            if (ops[j].event == CACHE_INVALIDATE7) ++out.inv7;
            if (ops[j].event == CCU_CLEAN_COLOR) ++out.ccu_clean_color;
            if (ops[j].event == CCU_CLEAN_DEPTH) ++out.ccu_clean_depth;
            if (ops[j].event == CCU_RESOLVE_CLEAN) ++out.resolve_clean;
            if (ops[j].event == CCU_INVALIDATE_COLOR || ops[j].event == CCU_INVALIDATE_DEPTH) ++out.ccu_inv;
        }
    };
    // A. bind+dispatch: dirty CCU/blit/UCHE at the final close.
    {
        std::vector<uint32_t> clear_words, set_words;
        emit_ep(kA840, {bind, disp}, false, clear_words);
        emit_ep(kA840, {bind, disp}, true, set_words);
        Tail tclear{}, tset{};
        tail_counts(clear_words, tclear);
        tail_counts(set_words, tset);
        CHECK(tclear.flush7 == 0 && tclear.ccu_clean_color >= 1 && tclear.cache_clean >= 1,
              "dirty close A840 unflagged: want CCU cleans + UCHE CACHE_CLEAN (ccu_c=%d clean=%d flush7=%d)",
              tclear.ccu_clean_color, tclear.cache_clean, tclear.flush7);
        if (trim) {
            CHECK(tset.cache_clean == 0 && tset.flush7 == 0 && tset.inv7 == 0 && tset.ccu_inv == 0,
                  "dirty close A840 flagged: want no UCHE clean/invalidate at the final close "
                  "(clean=%d flush7=%d inv7=%d ccu_inv=%d)",
                  tset.cache_clean, tset.flush7, tset.inv7, tset.ccu_inv);
            CHECK(tset.ccu_clean_color >= 1 && tset.ccu_clean_depth >= 1 && tset.resolve_clean >= 1 &&
                      tset.wmw >= 1 && tset.wfi >= 1,
                  "dirty close A840 flagged: want every dirty CCU/blit clean kept behind WMW+WFI "
                  "(ccu_c=%d ccu_d=%d resolve=%d wmw=%d wfi=%d)",
                  tset.ccu_clean_color, tset.ccu_clean_depth, tset.resolve_clean, tset.wmw, tset.wfi);
        } else {
            CHECK(set_words == clear_words,
                  "dirty close A840 flagged but trim inert: want byte-identical stream (words %u vs %u)",
                  static_cast<unsigned>(set_words.size()), static_cast<unsigned>(clear_words.size()));
        }
        std::printf("%-34s clear[clean=%d ccu_c=%d] set[clean=%d ccu_c=%d ccu_d=%d res=%d wmw=%d wfi=%d]\n",
                    "A840 bind+dispatch close", tclear.cache_clean, tclear.ccu_clean_color, tset.cache_clean,
                    tset.ccu_clean_color, tset.ccu_clean_depth, tset.resolve_clean, tset.wmw, tset.wfi);
    }
    // B. bind+dispatch+full barrier+dispatch: pure compute, only UCHE outstanding at the close.
    {
        std::vector<uint32_t> clear_words, set_words;
        emit_ep(kA840, {bind, disp, fullbar, disp}, false, clear_words);
        emit_ep(kA840, {bind, disp, fullbar, disp}, true, set_words);
        Tail tclear{}, tset{};
        tail_counts(clear_words, tclear);
        tail_counts(set_words, tset);
        CHECK(tclear.cache_clean >= 1,
              "pure-compute close A840 unflagged: want UCHE CACHE_CLEAN at the final close (clean=%d)",
              tclear.cache_clean);
        if (trim) {
            CHECK(tset.ops == 0,
                  "pure-compute close A840 flagged: want zero packets after the dispatch (ops=%d)", tset.ops);
            CHECK(set_words.size() < clear_words.size() &&
                      std::equal(set_words.begin(), set_words.end(), clear_words.begin()),
                  "pure-compute close A840 flagged: want the flagged stream a strict prefix of the "
                  "unflagged one (words %u vs %u)",
                  static_cast<unsigned>(set_words.size()), static_cast<unsigned>(clear_words.size()));
        } else {
            CHECK(set_words == clear_words,
                  "pure-compute close A840 flagged but trim inert: want byte-identical stream (words %u vs %u)",
                  static_cast<unsigned>(set_words.size()), static_cast<unsigned>(clear_words.size()));
        }
        std::printf("%-34s clear[clean=%d ops=%d] set[ops=%d words=%u/%u]\n", "A840 pure-compute close",
                    tclear.cache_clean, tclear.ops, tset.ops, static_cast<unsigned>(set_words.size()),
                    static_cast<unsigned>(clear_words.size()));
    }
    // C. The A830 keeps the full close even flagged (the trim gates on the A840 per-domain path).
    {
        std::vector<uint32_t> clear_words, set_words;
        emit_ep(NM_ADRENO830_CHIP_ID, {bind, disp}, false, clear_words);
        emit_ep(NM_ADRENO830_CHIP_ID, {bind, disp}, true, set_words);
        CHECK(set_words == clear_words,
              "A830 flagged: want byte-identical stream in both modes (words %u vs %u)",
              static_cast<unsigned>(set_words.size()), static_cast<unsigned>(clear_words.size()));
        std::printf("%-34s words=%u identical=%d\n", "A830 bind+dispatch close",
                    static_cast<unsigned>(set_words.size()), set_words == clear_words ? 1 : 0);
    }
}

// Register writes of an IB1 stream, in order: type-4 packets and CP_CONTEXT_REG_BUNCH pairs.
std::vector<std::pair<uint32_t, uint32_t>> reg_writes(const std::vector<uint32_t> &words) {
    std::vector<std::pair<uint32_t, uint32_t>> regs;
    for (size_t i = 0; i < words.size();) {
        const uint32_t w = words[i];
        if ((w >> 28) == 7u) {
            const uint32_t count = w & 0x7FFFu;
            if (((w >> 16) & 0x7Fu) == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t j = 0; j + 1u < count && i + 2u + j < words.size(); j += 2u) {
                    regs.emplace_back(words[i + 1u + j], words[i + 2u + j]);
                }
            }
            i += 1u + count;
        } else if ((w >> 28) == 4u) {
            const uint32_t count = w & 0x7Fu;
            for (uint32_t j = 0; j < count && i + 1u + j < words.size(); ++j) {
                regs.emplace_back(((w >> 8) & 0x7FFFFu) + j, words[i + 1u + j]);
            }
            i += 1u + count;
        } else {
            i += 1u;
        }
    }
    return regs;
}

// Packed D24S8 has no separate RB_STENCIL_BUFFER, but must still honor stencil state.
// Exercise the emitted draw body on both routes, including the unbound-stencil guard.
void test_stencil_state() {
    const auto ctrl = A6XX_RB_STENCIL_CNTL(.stencil_enable = true, .stencil_enable_bf = true, .stencil_read = true);
    const auto write_mask = A6XX_RB_STENCIL_WRITE_MASK(.wrmask = 0x3C, .bfwrmask = 0x3C);
    for (uint32_t chip : {NM_ADRENO829_CHIP_ID, NM_ADRENO830_CHIP_ID, NM_ADRENO830_CHIP_ID_KGSL, NM_ADRENO840_CHIP_ID}) {
        for (uint32_t mode : {NM_RENDER_MODE_SYSMEM, NM_RENDER_MODE_GMEM}) {
            for (uint32_t fmt : {NM_FMT_DEPTH32_FLOAT, NM_FMT_STENCIL8, NM_FMT_DEPTH32_FLOAT_STENCIL8,
                                 NM_FMT_DEPTH24_STENCIL8}) {
                Pass k{mode, 128, 128, 6, NM_LOAD_ACTION_CLEAR, false, true};
                k.depth_fmt = fmt;
                k.stencil_test = true;
                std::vector<uint32_t> words;
                nm_pm4_a8xx_reset_pass_emit_stats();
                const NmEmitStatus st = emit(chip, true, make_batch(k), &words);
                CHECK(st == NM_EMIT_OK, "stencil chip=%x mode=%u fmt=%u rc=%d", chip, mode, fmt, int(st));
                if (st != NM_EMIT_OK) continue;
                NmPm4PassEmitStats ps{};
                nm_pm4_a8xx_get_pass_emit_stats(&ps);
                CHECK((mode == NM_RENDER_MODE_GMEM ? ps.gmem_emitted : ps.sysmem_emitted) == 1,
                      "stencil chip=%x mode=%u fmt=%u unexpected route", chip, mode, fmt);
                bool enabled = false, wrote_mask = false, saw_ctrl = false;
                for (const auto &[reg, val] : reg_writes(words)) {
                    if (reg == ctrl.reg) {
                        saw_ctrl = true;
                        enabled |= (val & ctrl.value) == ctrl.value;
                    }
                    if (reg == write_mask.reg && val == write_mask.value) wrote_mask = true;
                }
                const bool expected = fmt != NM_FMT_DEPTH32_FLOAT;
                CHECK(saw_ctrl && enabled == expected && wrote_mask == expected,
                      "stencil chip=%x mode=%u fmt=%u control=%d enabled=%d mask=%d expected=%d",
                      chip, mode, fmt, saw_ctrl, enabled, wrote_mask, expected);
            }
        }
    }
}

// A sysmem MSAA clear uses a GMEM prepass. A packed store writes both aspects,
// so clearing just one must first load the other if the client requested LOAD.
void test_packed_msaa_clear() {
    const auto load = A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_LOAD, .sample_0 = true, .depth = true, .buffer_id = 8);
    const auto store = A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_STORE, .sample_0 = true, .depth = true, .buffer_id = 8);
    for (uint32_t samples : {2u, 4u}) {
        for (bool keep_depth : {false, true}) {
            Pass k{NM_RENDER_MODE_SYSMEM, 128, 128, 1, NM_LOAD_ACTION_LOAD, false, true};
            k.depth_fmt = NM_FMT_DEPTH24_STENCIL8;
            k.stencil_test = true;
            k.samples = samples;
            k.depth_load = keep_depth;
            k.stencil_load = !keep_depth;
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(NM_ADRENO830_CHIP_ID, true, make_batch(k), &words);
            CHECK(st == NM_EMIT_OK, "packed clear samples=%u keep_depth=%d rc=%d", samples, keep_depth, int(st));
            const auto clear = A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_CLEAR,
                                                        .clear_mask = keep_depth ? 0x8u : 0x7u, .buffer_id = 8);
            std::vector<uint32_t> ops;
            for (const auto &[reg, val] : reg_writes(words)) {
                if (reg == load.reg) ops.push_back(val);
            }
            const std::vector<uint32_t> expected{uint32_t(load.value), uint32_t(clear.value), uint32_t(store.value)};
            CHECK(ops == expected, "packed clear samples=%u keep_depth=%d expected LOAD/CLEAR/STORE, got %zu ops",
                  samples, keep_depth, ops.size());
        }
    }
}

// A8XX offsets of the LRZ registers (a6xx.xml, variants A8XX-), written out so the check does not use the packers.
constexpr uint32_t kRegLrzCbCntl = 0x8101u, kRegLrzBase = 0x8104u, kRegLrzFcBase = 0x8106u, kRegLrzPitch = 0x8108u,
                   kRegLrzCntl2 = 0x810bu, kRegLrzDepthClear = 0x810du, kRegLrzDepthInfo = 0x810fu,
                   kRegLrzSlicePitch = 0x8110u, kRegLrzCntl = 0x8212u;

struct LrzStream {
    std::vector<std::pair<uint32_t, uint32_t>> regs;
    unsigned clears = 0, flushes = 0;
    explicit LrzStream(const std::vector<uint32_t> &words) : regs(reg_writes(words)) {
        for (const Op &op : decode_pkt7(words)) {
            if (op.opcode != CP_EVENT_WRITE7) continue;
            if (op.event == LRZ_CLEAR) ++clears;
            if (op.event == LRZ_FLUSH_INVALIDATE) ++flushes; // 0x26, the LRZ cache flush on A7XX and later
        }
    }
    bool wrote(uint32_t reg, uint32_t val) const {
        for (const auto &r : regs) {
            if (r.first == reg && r.second == val) return true;
        }
        return false;
    }
    bool wrote_bits(uint32_t reg, uint32_t bits) const {
        for (const auto &r : regs) {
            if (r.first == reg && (r.second & bits) == bits) return true;
        }
        return false;
    }
    // The last value written to `reg`; ~0 if it was never written.
    uint32_t last(uint32_t reg) const {
        uint32_t v = ~0u;
        for (const auto &r : regs) {
            if (r.first == reg) v = r.second;
        }
        return v;
    }
    // The LRZ image of a slot at `va`: base, pitch register, slice pitch, double-buffer pitch, fast-clear base.
    bool has_image(uint64_t va, uint32_t pitch_reg, uint32_t slice_pitch, uint32_t layer_bytes) const {
        const uint64_t fc = va + 2ULL * layer_bytes;
        return wrote(kRegLrzBase, static_cast<uint32_t>(va)) && wrote(kRegLrzBase + 1u, static_cast<uint32_t>(va >> 32)) &&
               wrote(kRegLrzPitch, pitch_reg) && wrote(kRegLrzSlicePitch, slice_pitch) &&
               wrote(kRegLrzCbCntl, layer_bytes) && wrote(kRegLrzFcBase, static_cast<uint32_t>(fc)) &&
               wrote(kRegLrzFcBase + 1u, static_cast<uint32_t>(fc >> 32));
    }
};

void test_lrz(bool lrz_on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID, kA740 = 0x43050a01u;
    constexpr uint32_t kA840Scratch = 4u << 20, kUpstreamScratch = 2u << 20; // ffi lrz_scratch_bytes_for_chip
    constexpr uint32_t kLrzOn = A8XX_GRAS_LRZ_CNTL_ENABLE | A8XX_GRAS_LRZ_CNTL_LRZ_WRITE;
    struct {
        const char *name;
        uint32_t chip;
        bool gen8;
        Pass pass;
        uint32_t scratch;
        bool lrz; // LRZ runs with the built-in defaults
        // A840: GRAS_LRZ_BUFFER_PITCH value (PITCH in 64-byte units, ARRAY_PITCH in 256-byte units from bit 10),
        // slice pitch and layer size in bytes, from Mesa's fdl6_lrz_layout_init<A8XX> for chip 0x44050a31.
        uint32_t pitch_reg = 0, slice_pitch = 0, layer_bytes = 0;
    } const cases[] = {
        {"A840 depth 1024x768", kA840, true, {NM_RENDER_MODE_SYSMEM, 1024, 768, 3, NM_LOAD_ACTION_CLEAR, false, true},
         kA840Scratch, true, 0x00024002u, 12288u, 36864u},
        {"A840 depth 1008x600", kA840, true, {NM_RENDER_MODE_SYSMEM, 1008, 600, 3, NM_LOAD_ACTION_CLEAR, false, true},
         kA840Scratch, true, 0x0001e002u, 10240u, 30720u},
        {"A840 depth 3392x2400", kA840, true, {NM_RENDER_MODE_SYSMEM, 3392, 2400, 3, NM_LOAD_ACTION_CLEAR, false, true},
         kA840Scratch, true, 0x0011d005u, 97280u, 291840u},
        {"A840 depth 3392x2400 2 MiB", kA840, true,
         {NM_RENDER_MODE_SYSMEM, 3392, 2400, 3, NM_LOAD_ACTION_CLEAR, false, true}, kUpstreamScratch, false},
        {"A840 colour only 1024x768", kA840, true, {NM_RENDER_MODE_SYSMEM, 1024, 768, 3, NM_LOAD_ACTION_CLEAR},
         kA840Scratch, false},
        {"A830 depth 1024x768", kA830, true, {NM_RENDER_MODE_SYSMEM, 1024, 768, 3, NM_LOAD_ACTION_CLEAR, false, true},
         kA840Scratch, false},
        {"A740 depth 1024x768", kA740, false, {NM_RENDER_MODE_SYSMEM, 1024, 768, 3, NM_LOAD_ACTION_CLEAR, false, true},
         kUpstreamScratch, true},
    };
    for (const auto &k : cases) {
        const std::vector<uint8_t> batch = make_batch(k.pass);
        std::vector<uint32_t> plain, words;
        NmEmitStatus st = emit(k.chip, k.gen8, batch, &plain);
        CHECK(st == NM_EMIT_OK && !plain.empty(), "%s: emit without LRZ config rc=%d", k.name, static_cast<int>(st));
        nm_pm4_a8xx_reset_pass_emit_stats();
        LrzScratch lrz(k.scratch);
        st = emit(k.chip, k.gen8, batch, &words, &lrz);
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        const uint64_t counted = nm_pm4_a8xx_get_a840_lrz_passes();
        const bool want = lrz_on && k.lrz;
        const LrzStream s(words);
        if (!want) {
            CHECK(words == plain && counted == 0u, "%s: stream %s the one without LRZ config, a840_lrz=%llu; want it "
                  "equal and 0", k.name, words == plain ? "equals" : "differs from",
                  static_cast<unsigned long long>(counted));
        } else if (k.chip == kA840) {
            CHECK(s.has_image(kLrzVa, k.pitch_reg, k.slice_pitch, k.layer_bytes),
                  "%s: LRZ image registers: pitch=0x%08x slice_pitch=%u cb_cntl=%u base=0x%08x fc=0x%08x", k.name,
                  s.last(kRegLrzPitch), s.last(kRegLrzSlicePitch), s.last(kRegLrzCbCntl), s.last(kRegLrzBase),
                  s.last(kRegLrzFcBase));
            CHECK(s.last(kRegLrzDepthInfo) != ~0u && s.wrote(kRegLrzDepthClear, 0x3F800000u) && s.clears == 1u,
                  "%s: depth info / clear value 1.0 / one LRZ_CLEAR (clears=%u)", k.name, s.clears);
            CHECK(s.wrote_bits(kRegLrzCntl, kLrzOn) && s.flushes >= 1u && s.last(kRegLrzCntl) == 0u &&
                      s.last(kRegLrzCntl2) == 0u,
                  "%s: draws with LRZ test and write, then flush and both controls 0 (flushes=%u cntl=0x%x "
                  "cntl2=0x%x)", k.name, s.flushes, s.last(kRegLrzCntl), s.last(kRegLrzCntl2));
            CHECK(counted == 1u, "%s: a840_lrz=%llu, want 1", k.name, static_cast<unsigned long long>(counted));
        } else {
            CHECK(words != plain && s.clears == 1u && counted == 0u, "%s: the A7XX instance keeps its LRZ and is not "
                  "counted as A840 (clears=%u a840_lrz=%llu)", k.name, s.clears,
                  static_cast<unsigned long long>(counted));
        }
        std::printf("%-30s words=%u (no LRZ config %u) lrz_clear=%u lrz_flush=%u a840_lrz=%llu\n", k.name,
                    static_cast<unsigned>(words.size()), static_cast<unsigned>(plain.size()), s.clears, s.flushes,
                    static_cast<unsigned long long>(counted));
    }
    if (!lrz_on) return;
    // Cross-pass reuse: the pass above again, then a pass that loads the same depth target, on one tracker.
    LrzScratch lrz(kA840Scratch);
    Pass p{NM_RENDER_MODE_SYSMEM, 1024, 768, 3, NM_LOAD_ACTION_CLEAR, false, true};
    NmEmitStatus st = emit(kA840, true, make_batch(p), nullptr, &lrz);
    CHECK(st == NM_EMIT_OK && lrz.tracker.slots[0].valid == 1u && lrz.tracker.slots[0].depth_va == kDepthVa,
          "reuse: first pass rc=%d leaves slot 0 valid=%u", static_cast<int>(st), lrz.tracker.slots[0].valid);
    nm_pm4_a8xx_reset_pass_emit_stats();
    p.load = NM_LOAD_ACTION_LOAD;
    p.depth_load = true;
    std::vector<uint32_t> words;
    st = emit(kA840, true, make_batch(p), &words, &lrz);
    const LrzStream s(words);
    CHECK(st == NM_EMIT_OK && s.has_image(kLrzVa, 0x00024002u, 12288u, 36864u) && s.clears == 0u &&
              s.wrote(kRegLrzDepthClear, 0x3F800000u) && s.wrote_bits(kRegLrzCntl, A8XX_GRAS_LRZ_CNTL_ENABLE) &&
              s.flushes >= 1u && s.last(kRegLrzCntl) == 0u && s.last(kRegLrzCntl2) == 0u &&
              nm_pm4_a8xx_get_a840_lrz_passes() == 1u,
          "reuse: second pass rc=%d clears=%u flushes=%u a840_lrz=%llu; want slot 0 reused without a clear",
          static_cast<int>(st), s.clears, s.flushes,
          static_cast<unsigned long long>(nm_pm4_a8xx_get_a840_lrz_passes()));
    std::printf("%-30s lrz_clear=%u lrz_flush=%u a840_lrz=%llu\n", "A840 depth load, slot reused", s.clears,
                s.flushes, static_cast<unsigned long long>(nm_pm4_a8xx_get_a840_lrz_passes()));
}

// NM_A840_GMEM_LRZ (PR #71; default ON gen8, =0 restores the old GMEM stream):
// a multi-tile GMEM+VSC depth pass programs the tracker LRZ image before the binning pass, the
// binning IB2 writes LRZ (enable+write), LRZ_FLUSH_INVALIDATE lands before VSC_BINNING_END, the
// tile IB2 reads LRZ only (enable, no write), and a STORE slot stays valid for a LOAD reuse pass.
// 1-tile, STENCIL8, fb-fetch, MSAA and LOAD-miss passes and every A740 pass keep the stream they
// get without the LRZ tracker config. Modes: gmemlrz-on (no switch), gmemlrz-off (NM_A840_GMEM_LRZ=0).
void test_gmem_lrz(bool on, const char *rd_dir = nullptr) {
    constexpr uint32_t kA840 = 0x44050a31u;
    constexpr uint64_t kVscVa2 = 0x0000000126000000ULL;
    struct GOut {
        NmEmitStatus st = NM_EMIT_ERR_INVALID_ARGUMENT;
        std::vector<uint32_t> ib1, ib2;
    };
    auto emit_g = [&](uint32_t chip, bool gen8, const std::vector<uint8_t> &batch, LrzScratch *lrz,
                      const char *rd_path = nullptr) {
        GOut out;
        NmPm4EmitConfig cfg = live_cfg(chip);
        cfg.vsc_bo_va = kVscVa2;
        cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
        if (lrz) {
            cfg.lrz_scratch_va = kLrzVa;
            cfg.lrz_scratch_bytes = lrz->bytes;
            cfg.lrz_tracker = &lrz->tracker;
        }
        NmPm4SegmentedResult r{};
        out.st = gen8 ? nm_pm4_a8xx_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r)
                      : nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r);
        if (out.st == NM_EMIT_OK && r.words) {
            out.ib1.assign(r.words, r.words + r.word_count);
            if (r.ib2_words && r.ib2_word_count > 0u) out.ib2.assign(r.ib2_words, r.ib2_words + r.ib2_word_count);
            if (rd_path) {
                const NmEmitStatus wst = gen8 ? nm_pm4_a8xx_write_rd(&r, 0x0000000105000000ULL, rd_path)
                                              : nm_pm4_a740_write_rd(&r, 0x0000000105000000ULL, rd_path);
                CHECK(wst == NM_EMIT_OK, "write_rd %s rc=%d", rd_path, static_cast<int>(wst));
            }
        }
        if (gen8) nm_pm4_a8xx_result_free(&r); else nm_pm4_a740_result_free(&r);
        return out;
    };
    // Index of the first pkt7 event `ev` in `words` (-1 when absent), and LRZ CNTL write classes in IB2.
    auto ev_index = [](const std::vector<uint32_t> &words, uint32_t ev) {
        const std::vector<Op> ops = decode_pkt7(words);
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].opcode == CP_EVENT_WRITE7 && ops[i].event == ev) return static_cast<int>(i);
        }
        return -1;
    };
    auto cntl_classes = [](const std::vector<uint32_t> &ib2, unsigned &write_n, unsigned &read_n) {
        write_n = read_n = 0;
        for (const auto &r : reg_writes(ib2)) {
            if (r.first != kRegLrzCntl) continue;
            const bool en = (r.second & A8XX_GRAS_LRZ_CNTL_ENABLE) != 0u;
            const bool wr = (r.second & A8XX_GRAS_LRZ_CNTL_LRZ_WRITE) != 0u;
            if (en && wr) ++write_n;
            else if (en) ++read_n;
        }
    };
    struct GCase {
        const char *name;
        uint32_t chip;
        bool gen8;
        Pass pass;
        bool eligible; // with the defaults (gen8 on): GMEM LRZ programs the pass
    };
    const uint32_t G = NM_RENDER_MODE_GMEM, C = NM_LOAD_ACTION_CLEAR;
    // 3392x2400 is multi-tile on gen8 (1024x768 fits one A840 GMEM tile); all cases scissored so
    // no A840 sysmem rule takes them. The fb-fetch case stays at 2048x1536 (few tiles, so the
    // pre-VSC fb-fetch demotion does not take it to sysmem).
    const GCase cases[] = {
        {"A840 GMEM depth CLEAR mt", kA840, true, {G, 3392, 2400, 20, C, false, true}, true},
        {"A840 GMEM depth LOAD miss", kA840, true, {G, 3392, 2400, 20, C, false, true, true}, false},
        {"A840 GMEM depth 1tile", kA840, true, {G, 256, 256, 20, C, false, true}, false},
        {"A840 GMEM STENCIL8 mt", kA840, true,
         {G, 3392, 2400, 20, C, false, true, false, 0, 0, NM_FMT_STENCIL8}, false},
        {"A840 GMEM fb-fetch mt", kA840, true,
         {G, 2048, 1536, 20, C, false, true, false, 0, 0, NM_FMT_DEPTH32_FLOAT, false, NM_STORE_ACTION_STORE, 0, true}, false},
        {"A840 GMEM MSAA4x mt", kA840, true,
         {G, 3392, 2400, 20, C, false, true, false, 0, 0, NM_FMT_DEPTH32_FLOAT, false, NM_STORE_ACTION_STORE, 0, false, 4}, false},
    };
    for (const auto &k : cases) {
        const std::vector<uint8_t> batch = make_batch(k.pass, true);
        const bool is_clear_case = std::strcmp(k.name, "A840 GMEM depth CLEAR mt") == 0;
        const std::string plain_rd = rd_dir && is_clear_case ? std::string(rd_dir) + "/a840-gmemlrz-plain.rd" : "";
        const std::string got_rd = rd_dir && is_clear_case ? std::string(rd_dir) + "/a840-gmemlrz-clear.rd" : "";
        const GOut plain = emit_g(k.chip, k.gen8, batch, nullptr, plain_rd.empty() ? nullptr : plain_rd.c_str());
        CHECK(plain.st == NM_EMIT_OK && !plain.ib1.empty(), "%s: plain emit rc=%d [%s]", k.name,
              static_cast<int>(plain.st), k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        nm_pm4_a8xx_reset_pass_emit_stats();
        LrzScratch lrz(4u << 20);
        const GOut got = emit_g(k.chip, k.gen8, batch, &lrz, got_rd.empty() ? nullptr : got_rd.c_str());
        CHECK(got.st == NM_EMIT_OK && !got.ib1.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(got.st),
              k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        NmPm4PassEmitStats ps{};
        if (k.gen8) nm_pm4_a8xx_get_pass_emit_stats(&ps); else nm_pm4_a740_get_pass_emit_stats(&ps);
        const bool want = on && k.eligible;
        const bool same = got.ib1 == plain.ib1 && got.ib2 == plain.ib2;
        const LrzStream s(got.ib1);
        unsigned wr = 0, rd = 0;
        cntl_classes(got.ib2, wr, rd);
        const int i_clear = ev_index(got.ib1, LRZ_CLEAR);
        const int i_flush = ev_index(got.ib1, LRZ_FLUSH_INVALIDATE);
        const int i_bstart = ev_index(got.ib1, VSC_BINNING_START);
        const int i_bend = ev_index(got.ib1, VSC_BINNING_END);
        if (want) {
            CHECK(!same && ps.gmem_emitted == 1u && ps.sysmem_emitted == 0u,
                  "%s: gmem=%llu sysmem=%llu same_as_plain=%d, want a GMEM LRZ stream", k.name,
                  static_cast<unsigned long long>(ps.gmem_emitted),
                  static_cast<unsigned long long>(ps.sysmem_emitted), same ? 1 : 0);
            CHECK(s.has_image(kLrzVa, 0x0011d005u, 97280u, 291840u),
                  "%s: LRZ image regs (3392x2400 A840 layout) missing, pitch=0x%08x slice=%u cb=%u", k.name,
                  s.last(kRegLrzPitch), s.last(kRegLrzSlicePitch), s.last(kRegLrzCbCntl));
            CHECK(i_clear >= 0 && i_bstart > i_clear && i_bend > i_flush && i_flush >= 0,
                  "%s: event order clear=%d bin_start=%d flush=%d bin_end=%d, want clear<bin_start and "
                  "flush<bin_end", k.name, i_clear, i_bstart, i_flush, i_bend);
            CHECK(wr >= 1u && rd >= 1u,
                  "%s: IB2 LRZ CNTL write-class=%u read-class=%u, want binning writes and tile reads", k.name, wr, rd);
            CHECK(lrz.tracker.slots[0].valid == 1u && lrz.tracker.slots[0].depth_va == kDepthVa &&
                      lrz.tracker.slots[0].prev_dir == 1u,
                  "%s: slot0 valid=%u va=%llx dir=%u, want kept LESS slot", k.name, lrz.tracker.slots[0].valid,
                  static_cast<unsigned long long>(lrz.tracker.slots[0].depth_va), lrz.tracker.slots[0].prev_dir);
            if (std::strcmp(k.name, "A840 GMEM depth CLEAR mt") == 0) {
                // Cross-pass LOAD reuse on the same tracker: same image, no LRZ_CLEAR, still kept.
                Pass lp = k.pass;
                lp.depth_load = true;
                lp.load = NM_LOAD_ACTION_LOAD;
                const GOut got2 = emit_g(k.chip, k.gen8, make_batch(lp, true), &lrz);
                const LrzStream s2(got2.ib1);
                unsigned wr2 = 0, rd2 = 0;
                cntl_classes(got2.ib2, wr2, rd2);
                const int f2 = ev_index(got2.ib1, LRZ_FLUSH_INVALIDATE), b2 = ev_index(got2.ib1, VSC_BINNING_END);
                CHECK(got2.st == NM_EMIT_OK && s2.clears == 0u &&
                          s2.has_image(kLrzVa, 0x0011d005u, 97280u, 291840u) && f2 >= 0 && b2 > f2 && wr2 >= 1u &&
                          rd2 >= 1u && lrz.tracker.slots[0].valid == 1u,
                      "GMEM LOAD reuse: rc=%d clears=%u flush=%d bin_end=%d wr=%u rd=%u slot_valid=%u, want "
                      "reuse without clear", static_cast<int>(got2.st), s2.clears, f2, b2, wr2, rd2,
                      lrz.tracker.slots[0].valid);
                std::printf("%-30s reuse clears=%u flush=%d wr=%u rd=%u slot_valid=%u\n", "A840 GMEM depth LOAD reuse",
                            s2.clears, f2, wr2, rd2, lrz.tracker.slots[0].valid);
            }
        } else {
            CHECK(same, "%s: stream %s the no-tracker stream (on=%d eligible=%d)", k.name,
                  same ? "equals" : "DIFFERS from", on ? 1 : 0, k.eligible ? 1 : 0);
            CHECK(s.clears == 0u && !s.wrote(kRegLrzBase, static_cast<uint32_t>(kLrzVa)),
                  "%s: no LRZ image may be programmed (clears=%u)", k.name, s.clears);
        }
        std::printf("%-30s gmem=%llu sysmem=%llu same=%d clears=%u flush=%u wr=%u rd=%u base_wrote=%d\n", k.name,
                    static_cast<unsigned long long>(ps.gmem_emitted),
                    static_cast<unsigned long long>(ps.sysmem_emitted), same ? 1 : 0, s.clears, s.flushes, wr, rd,
                    s.wrote(kRegLrzBase, static_cast<uint32_t>(kLrzVa)) ? 1 : 0);
    }
}

// The early depth table in the tile path may never change a picture. The binning pass runs every draw's vertex work ahead
// of the tiles, so a draw that writes the table there also rejects fragments of draws BEFORE it. That is right only while
// the earlier draw is hidden by it. Example (LESS): a solid surface at 0.9, a see-through one at 0.5 that writes depth, a
// solid one at 0.7. The third fails against 0.5, yet its table entry rejects the first, which shows through the second.
//
// Each case is emitted, the table's enable and write bits are read back per draw from the binning IB and from the tile
// IB, and a small model of one 16-pixel block runs the draws once with the table and once without. Colour, depth and
// stencil must be equal. Fixed cases first (what the third draw may do is checked by name), then random passes. Both also
// with reversed depth (clear 0.0, GREATER), as many games draw.
struct TableDraw {
    float z = 0.5f;
    uint32_t cmp = NM_COMPARE_LESS;
    bool zwrite = true;
    // The pass has two colour attachments. OneOfTwo writes the first and leaves the second alone (write mask 0). The sample
    // mask of NoSample is 0: it writes neither colour nor depth.
    enum Pipe { Solid, Blend, PartMask, NoColour, Discard, ReadsPicture, OneOfTwo, NoSample, kPipes } pipe = Solid;
    bool sten = false;
    uint32_t sfunc = NM_COMPARE_ALWAYS, sref = 0;
    uint32_t sfail = 0, zfail = 0, zpass = 0;   // 0 keep, 1 zero, 2 replace, 3 increment
};
struct TablePass {
    bool sysmem = false;
    uint32_t barrier_before = UINT32_MAX;
    bool raster_feedback = false, depth_load = false, combined_stencil = false;
    uint32_t index_count = 0;
    bool tiny_scissor = false, boundary_fences = false, mid_wait = false;
    uint32_t tail_mrt = 0; // 3 or 6: D32, one disjoint final fetch and its automatic dependency
};
std::vector<uint8_t> make_table_batch(const std::vector<TableDraw> &draws, float clear, TablePass pass = {}) {
    const uint32_t W = pass.tail_mrt ? 3840 : 3392, H = pass.tail_mrt ? 2160 : 2400;
    constexpr uint64_t kColor2Va = 0x0000000130000000ULL;
    const uint16_t dfmt = (pass.sysmem || pass.tail_mrt) && !pass.combined_stencil ? NM_FMT_DEPTH32_FLOAT : NM_FMT_DEPTH32_FLOAT_STENCIL8;
    NmA740Tiled63Layout dl{};
    CHECK(nm_a740_compute_tiled63_layout(W, H, dfmt, 1, 1, &dl) == NM_EMIT_OK, "depth-stencil layout");
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, kColorVa, static_cast<uint64_t>(W) * 4u * H, NM_FMT_BGRA8_UNORM, W, H, W * 4u),
        make_res(5, NM_RES_TEXTURE_2D, kColor2Va, static_cast<uint64_t>(W) * 4u * H, NM_FMT_BGRA8_UNORM, W, H, W * 4u),
        make_res(4, NM_RES_TEXTURE_2D, kDepthVa, dl.total_bo_bytes, dfmt, W, H, dl.pixel_pitch),
        make_res(2, NM_RES_SHADER_BINARY, kVsVa, 4096),
        make_res(3, NM_RES_SHADER_BINARY, kFsVa, 4096),
    };
    ress[2].layout = NM_LAYOUT_TILED_6_3;
    constexpr uint64_t indices = 0x140000000ULL;
    if (pass.index_count) ress.push_back(make_res(6, NM_RES_BUFFER, indices, 4096));
    std::vector<uint8_t> payload;
    auto push = [&](const void *v, size_t n) {
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + n);
        std::memcpy(payload.data() + off, v, n);
        return off;
    };
    NmRenderPassBeginPayload rp{};
    rp.render_mode = pass.sysmem ? NM_RENDER_MODE_SYSMEM : NM_RENDER_MODE_GMEM;
    rp.color_count = pass.tail_mrt ? pass.tail_mrt : 2;
    rp.sample_count = 1;
    rp.render_width = W;
    rp.render_height = H;
    rp.colors[0].va = kColorVa;
    rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
    rp.colors[0].width = W;
    rp.colors[0].height = H;
    rp.colors[0].stride_bytes = W * 4u;
    rp.colors[0].array_pitch_bytes = static_cast<uint64_t>(W) * 4u * H;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].layout = NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp.colors[1] = rp.colors[0];
    rp.colors[1].va = kColor2Va;
    for (uint32_t i = 2; i < rp.color_count; ++i) {
        rp.colors[i] = rp.colors[0];
        rp.colors[i].va = 0x160000000ULL + i * 0x4000000ULL;
        auto extra = ress[0];
        extra.token.id = 8 + i;
        extra.gpu_addr.va = rp.colors[i].va;
        ress.insert(ress.begin() + i + 1u, extra);
    }
    const uint32_t shaders = rp.color_count + 1;
    rp.has_depth_stencil = 1;
    rp.depth_stencil.va = kDepthVa;
    rp.depth_stencil.size_bytes = dl.total_bo_bytes;
    rp.depth_stencil.width = W;
    rp.depth_stencil.height = H;
    rp.depth_stencil.stride_bytes = dl.pixel_pitch;
    rp.depth_stencil.array_pitch_bytes = dl.layer_size;
    rp.depth_stencil.pixel_format = dfmt;
    rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp.depth_stencil.load_action = pass.depth_load ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
    rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
    std::memcpy(&rp.depth_stencil.clear_value[0], &clear, sizeof(clear));
    const uint32_t rp_off = push(&rp, sizeof(rp));
    uint32_t pipe_off[TableDraw::kPipes], pipe_bytes = 0;
    for (int k = 0; k < TableDraw::kPipes; ++k) {
        Pipe p = blend_pipe();
        if (pass.sysmem && k != TableDraw::Blend) p.link.flags |= NM_LINK_FLAG_FS_NO_SIDE_EFFECTS;
        const uint32_t blend = k == TableDraw::Blend ? 1u : 0u;
        const uint32_t mask = k == TableDraw::PartMask ? 0x7u : k == TableDraw::NoColour ? 0u : 0xFu;
        p.pl.blend_enable = p.mrt.mrts[0].blend_enable = blend;
        p.pl.color_write_mask = p.mrt.mrts[0].color_write_mask = mask;
        p.mrt.mrt_count = 2;
        p.mrt.mrts[1] = p.mrt.mrts[0];
        p.mrt.mrts[1].ps_output_regid = 0x25;
        if (k == TableDraw::OneOfTwo) p.mrt.mrts[1].color_write_mask = 0u;
        if (k == TableDraw::Discard) p.link.flags |= NM_LINK_FLAG_FS_HAS_KILL;
        if (k == TableDraw::ReadsPicture) p.pl.fs_flags |= (1u << 8);
        if (k == TableDraw::NoSample) p.ext2.masked_samples = 1u;
        if (pass.tail_mrt) {
            p.pl.fs_flags |= NM_FS_NO_BINDING_WRITES;
            if (k == TableDraw::NoColour) p.pl.fs_flags &= ~NM_FS_NO_BINDING_WRITES;
            p.link.flags |= NM_LINK_FLAG_FS_NO_SIDE_EFFECTS;
            p.mrt.mrt_count = rp.color_count;
            const bool lighting = k == TableDraw::ReadsPicture;
            if (lighting) p.pl.fs_flags |= (rp.color_count == 3 ? 3u : 39u) << 8;
            for (uint32_t i = 0; i < rp.color_count; ++i) {
                auto &m = p.mrt.mrts[i];
                m = p.mrt.mrts[0];
                m.ps_output_regid = 4u * i;
                m.color_write_mask = lighting ? (i == (rp.color_count == 3 ? 2u : 4u) ? 15u : 0u) : mask;
            }
            p.pl.color_write_mask = p.mrt.mrts[0].color_write_mask;
        }
        pipe_off[k] = push(&p.pl, sizeof(p.pl));
        push(&p.mrt, sizeof(p.mrt));
        push(&p.link, sizeof(p.link));
        push(&p.ext2, sizeof(p.ext2));
        pipe_bytes = static_cast<uint32_t>(payload.size()) - pipe_off[k];
    }
    NmViewportScissorPayload vp{};
    vp.width = static_cast<float>(W);
    vp.height = static_cast<float>(H);
    vp.zfar = 1.0f;
    vp.scissor_w = pass.tiny_scissor ? 64 : W;
    vp.scissor_h = pass.tiny_scissor ? 64 : H;
    vp.viewport_count = 1;
    vp.guardband_horz = 511;
    vp.guardband_vert = 511;
    const uint32_t vp_off = push(&vp, sizeof(vp));
    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    auto cmd = [&](uint16_t op, uint32_t off, uint32_t bytes) -> NmCommandRecord & {
        NmCommandRecord c{};
        c.opcode = op;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = off;
        c.payload_bytes = bytes;
        cmds.push_back(c);
        return cmds.back();
    };
    {
        NmCommandRecord &c = cmd(NM_CMD_BEGIN_PASS, rp_off, sizeof(rp));
        c.resource_count = shaders;
        if (pass.raster_feedback) c.inline_args[2] |= NM_BEGIN_PASS_FLAG_RASTER_ORDER_FEEDBACK;
        c.inline_args[0] = 1;
        c.inline_args[1] = 1;
        rels.push_back(NmRelocEntry{0, 0, 0, kColorVa, 2, 0});
        rels.push_back(NmRelocEntry{0, 1, 0, kColor2Va, 2, 0});
        rels.push_back(NmRelocEntry{0, 2, 0, kDepthVa, 2, 0});
        for (uint32_t i = 2; i < rp.color_count; ++i)
            rels.push_back(NmRelocEntry{0, i + 1, 0, rp.colors[i].va, 2, 0});
    }
    if (pass.boundary_fences) cmd(NM_CMD_WAIT_FENCE, 0, 0);
    std::vector<TableDraw> all = draws;
    TableDraw idle;                 // fills the pass up to 20 draws, so that no few-draw rule takes it off the tile path
    idle.pipe = TableDraw::NoColour;
    idle.zwrite = false;
    idle.cmp = clear == 0.0f ? NM_COMPARE_GREATER : NM_COMPARE_LESS;
    while (!pass.sysmem && !pass.tail_mrt && all.size() < 20u) all.push_back(idle);
    for (size_t i = 0; i < all.size(); ++i) {
        const TableDraw &d = all[i];
        if (i == 1 && pass.mid_wait) cmd(NM_CMD_WAIT_FENCE, 0, 0);
        if (i == pass.barrier_before) {
            auto &b = cmd(NM_CMD_BARRIER, 0, 0);
            b.flags |= NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
        }
        const uint32_t ci = static_cast<uint32_t>(cmds.size());
        NmCommandRecord &b = cmd(NM_CMD_BIND_RENDER_PIPELINE, pipe_off[d.pipe], pipe_bytes);
        b.resource_start = shaders;
        b.resource_count = 2;
        rels.push_back(NmRelocEntry{ci, shaders, 0, kVsVa, 4, 0});
        rels.push_back(NmRelocEntry{ci, shaders + 1, 0, kFsVa, 4, 0});
        if (i == 0) cmd(NM_CMD_SET_VIEWPORT_SCISSOR, vp_off, sizeof(vp));
        NmDepthStencilPayload ds{};
        ds.depth_test_enable = 1;
        ds.depth_write_enable = d.zwrite ? 1u : 0u;
        ds.depth_compare_func = d.cmp;
        if (d.sten) {
            ds.stencil_enable = 1;
            ds.stencil_front_word = d.sfunc | (d.sfail << 4) | (d.zpass << 8) | (d.zfail << 12) | (1u << 16);
            ds.stencil_back_word = ds.stencil_front_word;
            ds.stencil_read_write_mask = 0xFFFFFFFFu;
        }
        cmd(NM_CMD_SET_DEPTH_STENCIL_STATE, push(&ds, sizeof(ds)), sizeof(ds));
        if (pass.tail_mrt && d.pipe == TableDraw::ReadsPicture) {
            auto &dep = cmd(NM_CMD_BARRIER, 0, 0);
            dep.flags |= NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            dep.inline_args[0] = 1;
            dep.inline_args[3] = NM_BARRIER_AUTO_FB_FETCH;
        }
        if (pass.index_count && d.pipe != TableDraw::ReadsPicture) {
            auto &idx = cmd(NM_CMD_DRAW_INDEXED_PRIMITIVES, 0, 0);
            idx.inline_args[0] = indices;
            idx.inline_args[1] = NM_PRIM_TRIANGLE_STRIP;
            idx.inline_args[2] = (1ULL << 32u) | pass.index_count;
            idx.inline_args[4] = 2u * pass.index_count;
            idx.resource_start = shaders + 2;
            idx.resource_count = 1;
            rels.push_back({static_cast<uint32_t>(cmds.size() - 1), shaders + 2, 0, indices, 1, 0});
            continue;
        }
        NmCommandRecord &c = cmd(NM_CMD_DRAW_PRIMITIVES, 0, 0);
        c.inline_args[0] = NM_PRIM_TRIANGLE_STRIP;
        c.inline_args[1] = 0ULL | (4ULL << 32);
        c.inline_args[2] = 1ULL;
    }
    if (pass.boundary_fences) cmd(NM_CMD_SIGNAL_FENCE, 0, 0);
    NmCommandRecord &e = cmd(NM_CMD_END_PASS, 0, 0);
    e.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    e.inline_args[0] = 1;
    return build_batch(cmds, ress, rels, payload);
}

bool cmp_ok(uint32_t f, float a, float b) {
    switch (f) {
    case NM_COMPARE_NEVER: return false;
    case NM_COMPARE_LESS: return a < b;
    case NM_COMPARE_EQUAL: return a == b;
    case NM_COMPARE_LESS_EQUAL: return a <= b;
    case NM_COMPARE_GREATER: return a > b;
    case NM_COMPARE_NOT_EQUAL: return a != b;
    case NM_COMPARE_GREATER_EQUAL: return a >= b;
    default: return true;
    }
}

struct Block {
    static constexpr int N = 16;
    uint64_t colour[2][N];
    float depth[N];
    uint32_t stencil[N];
    bool operator==(const Block &o) const {
        return std::equal(colour[0], colour[0] + N, o.colour[0]) && std::equal(colour[1], colour[1] + N, o.colour[1]) &&
               std::equal(depth, depth + N, o.depth) && std::equal(stencil, stencil + N, o.stencil);
    }
};
// GRAS_LRZ_CNTL in force at a draw.
struct TableBits {
    bool enable = false, write = false, greater = false;
};
// Runs the draws on one block that every draw covers. `bin` / `tile`: the table bits per draw, or null for no table.
Block run_block(const std::vector<TableDraw> &draws, float clear, const std::vector<TableBits> *bin, const std::vector<TableBits> *tile) {
    float table = clear;   // the farthest depth a pixel of the block can have
    std::vector<bool> hidden(draws.size(), false);
    auto rejects = [&](const TableBits &t, float z) { return t.enable && (t.greater ? z < table : z > table); };
    if (bin) {
        for (size_t i = 0; i < draws.size(); ++i) {
            const TableBits &t = (*bin)[i];
            if (rejects(t, draws[i].z)) hidden[i] = true;
            else if (t.enable && t.write) table = t.greater ? std::max(table, draws[i].z) : std::min(table, draws[i].z);
        }
    }
    Block b{};
    // The stencil starts out different from pixel to pixel, as a mask an earlier pass left does.
    for (int p = 0; p < Block::N; ++p) b.depth[p] = clear, b.colour[0][p] = b.colour[1][p] = 1u, b.stencil[p] = static_cast<uint32_t>(p % 3);
    for (size_t i = 0; i < draws.size(); ++i) {
        const TableDraw &d = draws[i];
        if (hidden[i] || (tile && rejects((*tile)[i], d.z))) continue;
        for (int p = 0; p < Block::N; ++p) {
            if (d.pipe == TableDraw::NoSample) continue;
            if (d.pipe == TableDraw::Discard && ((p * 7 + static_cast<int>(i) * 5) & 4)) continue;
            auto op = [&](uint32_t o) {
                if (o == 1u) b.stencil[p] = 0u;
                else if (o == 2u) b.stencil[p] = d.sref;
                else if (o == 3u) b.stencil[p] = std::min(b.stencil[p] + 1u, 255u);
            };
            if (d.sten && !cmp_ok(d.sfunc, static_cast<float>(d.sref), static_cast<float>(b.stencil[p]))) {
                op(d.sfail);
                continue;
            }
            if (!cmp_ok(d.cmp, d.z, b.depth[p])) {
                if (d.sten) op(d.zfail);
                continue;
            }
            if (d.sten) op(d.zpass);
            if (d.zwrite) b.depth[p] = d.z;
            const uint64_t id = (i + 2u) * 0x9E3779B97F4A7C15ull;
            for (int a = 0; a < 2; ++a) {
                uint64_t &c = b.colour[a][p];
                if (d.pipe == TableDraw::NoColour || (d.pipe == TableDraw::OneOfTwo && a == 1)) continue;
                if (d.pipe == TableDraw::Solid || d.pipe == TableDraw::Discard || d.pipe == TableDraw::OneOfTwo) c = id;
                else c = (c ^ id) * 0x100000001B3ull + (c >> 9);   // what was there still shows
            }
        }
    }
    return b;
}

void test_gmem_lrz_picture() {
    constexpr uint32_t kA840 = 0x44050a31u;
    struct Emitted {
        bool ok = false, tiles = false, table = false;
        std::vector<TableBits> bin, tile;
    };
    auto emit_draws = [&](const std::vector<TableDraw> &draws, float clear) {
        Emitted e;
        const std::vector<uint8_t> batch = make_table_batch(draws, clear);
        LrzScratch lrz(4u << 20);
        NmPm4EmitConfig cfg = live_cfg(kA840);
        cfg.vsc_bo_va = 0x0000000126000000ULL;
        cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
        cfg.lrz_scratch_va = kLrzVa;
        cfg.lrz_scratch_bytes = lrz.bytes;
        cfg.lrz_tracker = &lrz.tracker;
        nm_pm4_a8xx_reset_pass_emit_stats();
        NmPm4SegmentedResult r{};
        const NmEmitStatus st = nm_pm4_a8xx_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r);
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        e.tiles = ps.gmem_emitted == 1u && ps.sysmem_emitted == 0u;
        std::vector<TableBits> seen;   // one entry per draw packet: the tile IB2's draws first, then the binning IB2's
        TableBits cur;
        for (uint32_t i = 0; st == NM_EMIT_OK && r.ib2_words && i < r.ib2_word_count;) {
            const uint32_t w = r.ib2_words[i];
            if ((w >> 28) == 4u) {
                const uint32_t n = w & 0x7Fu, reg = (w >> 8) & 0x3FFFFu;
                for (uint32_t j = 0; j < n; ++j) {
                    if (reg + j != kRegLrzCntl) continue;
                    const uint32_t v = r.ib2_words[i + 1u + j];
                    cur.enable = (v & A8XX_GRAS_LRZ_CNTL_ENABLE) != 0u;
                    cur.write = (v & A8XX_GRAS_LRZ_CNTL_LRZ_WRITE) != 0u;
                    cur.greater = (v & A8XX_GRAS_LRZ_CNTL_GREATER) != 0u;
                }
                i += 1u + n;
            } else if ((w >> 28) == 7u) {
                if (((w >> 16) & 0x7Fu) == CP_DRAW_INDX_OFFSET) seen.push_back(cur);
                i += 1u + (w & 0x3FFFu);
            } else {
                ++i;   // padding between the two blocks
            }
        }
        e.table = LrzStream(std::vector<uint32_t>(r.words, r.words + r.word_count)).wrote(kRegLrzBase, static_cast<uint32_t>(kLrzVa));
        nm_pm4_a8xx_result_free(&r);
        const size_t n = std::max<size_t>(draws.size(), 20u);
        e.ok = st == NM_EMIT_OK && seen.size() == 2u * n;
        if (e.ok) {
            e.tile.assign(seen.begin(), seen.begin() + static_cast<long>(draws.size()));
            e.bin.assign(seen.begin() + static_cast<long>(n), seen.begin() + static_cast<long>(n + draws.size()));
        }
        return e;
    };
    auto same = [](const std::vector<TableDraw> &draws, float clear, const Emitted &e) {
        return run_block(draws, clear, &e.bin, &e.tile) == run_block(draws, clear, nullptr, nullptr);
    };

    TableDraw far, mid, near;   // 0.9, 0.5 and 0.7, in this order
    far.z = 0.9f;
    mid.z = 0.5f;
    near.z = 0.7f;
    TableDraw blend = mid, part = mid, solid = mid, sten = mid, stenOnly = mid, noColour = mid, reads = mid, kill = mid, one = mid;
    TableDraw noSample = mid;
    blend.pipe = TableDraw::Blend;
    part.pipe = TableDraw::PartMask;
    noColour.pipe = TableDraw::NoColour;
    reads.pipe = TableDraw::ReadsPicture;
    kill.pipe = TableDraw::Discard;
    one.pipe = TableDraw::OneOfTwo;
    noSample.pipe = TableDraw::NoSample;
    sten.sten = true;
    sten.sfunc = NM_COMPARE_EQUAL;
    stenOnly = sten;
    stenOnly.zwrite = false;
    TableDraw blendNoWrite = blend;
    blendNoWrite.zwrite = false;
    const struct {
        const char *name;
        TableDraw second;
        bool thirdWrites;   // may the third draw write the table?
        bool table;         // the pass uses the table at all
    } fixed[] = {
        {"all solid", solid, true, true},
        {"see-through, writes depth", blend, false, true},
        {"see-through, no depth write", blendNoWrite, true, true},
        {"writes three of four channels", part, false, true},
        {"leaves one of two attachments alone", one, false, true},
        {"depth only, after colour", noColour, false, true},
        {"stencil may reject, writes depth", sten, false, true},
        {"stencil may reject, no depth write", stenOnly, false, true},
        {"discards", kill, true, true},
        {"sample mask 0", noSample, true, true},
        {"reads the picture", reads, false, false},   // such a pass gets no table in the tile path at all
    };
    for (const bool reversed : {false, true}) for (const auto &k : fixed) {
        std::vector<TableDraw> draws = {far, k.second, near};
        if (reversed) for (TableDraw &d : draws) d.z = 1.0f - d.z, d.cmp = NM_COMPARE_GREATER;
        const float clear = reversed ? 0.0f : 1.0f;
        const std::string name = std::string(k.name) + (reversed ? " (reversed)" : "");
        const char *const n = name.c_str();
        const Emitted e = emit_draws(draws, clear);
        CHECK(e.table == k.table, "table case '%s': the pass %s the table", n, e.table ? "uses" : "does not use");
        if (!k.table) {
            std::printf("%-46s the pass has no table: %d\n", n, e.table ? 0 : 1);
            continue;
        }
        CHECK(e.ok, "table case '%s': not emitted as expected", n);
        if (!e.ok) continue;
        CHECK(e.tiles && e.bin[0].enable && e.bin[0].write, "table case '%s': the first draw writes the table", n);
        CHECK(e.bin[0].greater == reversed, "table case '%s': the table's direction", n);
        CHECK(nm_pm4_a8xx_get_a840_gmem_lrz_passes() == 1u && nm_pm4_a8xx_get_a840_gmem_lrz_stopped() == (k.thirdWrites ? 0u : 1u),
              "table case '%s': counters lrz=%llu lrz_stop=%llu", n,
              static_cast<unsigned long long>(nm_pm4_a8xx_get_a840_gmem_lrz_passes()),
              static_cast<unsigned long long>(nm_pm4_a8xx_get_a840_gmem_lrz_stopped()));
        const bool third = e.bin[2].enable && e.bin[2].write;
        CHECK(third == k.thirdWrites, "table case '%s': third draw %s the table, want %s", n, third ? "writes" : "does not write",
              k.thirdWrites ? "it to" : "it not to");
        CHECK(same(draws, clear, e), "table case '%s': the picture differs from the one without the table (a hole)", n);
        std::printf("%-46s third draw writes the table: %d, picture as without it: %d\n", n, third ? 1 : 0, same(draws, clear, e) ? 1 : 0);
    }

    uint64_t rng = 0x2545F4914F6CDD1Dull;
    auto rnd = [&](uint32_t n) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return static_cast<uint32_t>((rng >> 20) % n);
    };
    unsigned passes = 0, holes = 0, tiled = 0, writes = 0, reversed = 0, drawn = 0;
    for (; passes < 20000u; ++passes) {
        std::vector<TableDraw> draws(3u + rnd(7u));
        const bool greater = rnd(3u) == 0u;   // reversed depth
        const float clear = greater ? 0.0f : 1.0f;
        for (auto &d : draws) {
            d.z = static_cast<float>(1u + rnd(9u)) / 10.0f;
            const uint32_t c = rnd(20u);
            d.cmp = c < 12u ? (greater ? NM_COMPARE_GREATER : NM_COMPARE_LESS)
                  : c < 16u ? (greater ? NM_COMPARE_GREATER_EQUAL : NM_COMPARE_LESS_EQUAL) : c - 16u == 0u ? NM_COMPARE_EQUAL
                  : c - 16u == 1u ? NM_COMPARE_ALWAYS : c - 16u == 2u ? (greater ? NM_COMPARE_LESS : NM_COMPARE_GREATER) : NM_COMPARE_NOT_EQUAL;
            d.zwrite = rnd(4u) != 0u;
            const uint32_t q = rnd(13u);
            d.pipe = q < 6u ? TableDraw::Solid : q < 8u ? TableDraw::Blend : q == 8u ? TableDraw::PartMask
                   : q == 9u ? TableDraw::NoColour : q == 10u ? TableDraw::OneOfTwo : TableDraw::Discard;
            d.sten = rnd(4u) == 0u;
            if (d.sten) {
                const uint32_t f = rnd(4u);
                d.sfunc = f < 2u ? NM_COMPARE_ALWAYS : f == 2u ? NM_COMPARE_EQUAL : NM_COMPARE_NOT_EQUAL;
                d.sref = rnd(3u);
                d.sfail = rnd(3u) ? 0u : 1u + rnd(3u);
                d.zfail = rnd(3u) ? 0u : 1u + rnd(3u);
                d.zpass = rnd(2u) ? 0u : 1u + rnd(3u);
            }
        }
        const Emitted e = emit_draws(draws, clear);
        CHECK(e.ok, "random pass %u: not emitted as expected", passes);
        if (!e.ok) break;
        for (const auto &t : e.bin) writes += t.enable && t.write;
        const Block with = run_block(draws, clear, &e.bin, &e.tile), without = run_block(draws, clear, nullptr, nullptr);
        reversed += greater;
        drawn += greater && !(without == run_block({}, clear, nullptr, nullptr));
        if (!(with == without) && holes++ < 3u) {
            std::fprintf(stderr, "random pass %u%s differs with the table:\n", passes, greater ? " (reversed)" : "");
            for (size_t i = 0; i < draws.size(); ++i) {
                const TableDraw &d = draws[i];
                std::fprintf(stderr, "  %zu z=%.1f cmp=%u zwrite=%d pipe=%d sten=%d func=%u ref=%u ops=%u/%u/%u  bin enable=%d write=%d tile enable=%d\n",
                             i, static_cast<double>(d.z), d.cmp, d.zwrite, static_cast<int>(d.pipe), d.sten, d.sfunc, d.sref, d.sfail, d.zfail,
                             d.zpass, e.bin[i].enable, e.bin[i].write, e.tile[i].enable);
            }
        }
        tiled += e.tiles;
    }
    CHECK(holes == 0u, "%u of %u random passes show another picture with the table", holes, passes);
    CHECK(tiled == passes && writes > passes / 4u, "the random passes use the tile path (%u of %u) and the table (%u writes)", tiled,
          passes, writes);
    CHECK(drawn > reversed / 2u, "only %u of %u passes with reversed depth draw anything", drawn, reversed);
    std::printf("random passes: %u (%u with reversed depth, %u of them draw), table writes in binning: %u, other picture with the table: %u\n",
                passes, reversed, drawn, writes, holes);
}

// NM_A840_DSRESOLVE (default ON gen8, =0 rejects): a sysmem MSAA
// Depth32Float pass with a depth resolve target ends with an A2D scale blit whose SRC info
// carries samples=4x and samples_average=0 (sample 0, Mesa tu_clear_blit.cc:6041) and whose
// DST base is the 1x resolve texture. A7XX and NM_A840_DSRESOLVE=0 reject the batch.
// Modes: dsres-on (no switch in env), dsres-off (NM_A840_DSRESOLVE=0).
void test_dsresolve(bool ds_on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA740 = 0x43050a01u;
    constexpr uint64_t kDsDstVa = 0x0000000116000000ULL;
    NmA740Tiled63Layout dl{}, dlr{};
    CHECK(nm_a740_compute_tiled63_layout(256, 256, NM_FMT_DEPTH32_FLOAT, 4, 1, &dl) == NM_EMIT_OK, "dsres layout4x");
    CHECK(nm_a740_compute_tiled63_layout(256, 256, NM_FMT_DEPTH32_FLOAT, 1, 1, &dlr) == NM_EMIT_OK, "dsres layout1x");
    std::vector<NmResourceDescriptor> ress = {
        make_res(4, NM_RES_TEXTURE_2D, kDepthVa, dl.total_bo_bytes, NM_FMT_DEPTH32_FLOAT, 256, 256, dl.pixel_pitch),
        make_res(6, NM_RES_TEXTURE_2D, kDsDstVa, dlr.total_bo_bytes, NM_FMT_DEPTH32_FLOAT, 256, 256, dlr.pixel_pitch),
    };
    ress[0].layout = NM_LAYOUT_TILED_6_3;
    ress[1].layout = NM_LAYOUT_TILED_6_3;
    NmRenderPassBeginPayload rp{};
    rp.render_mode = NM_RENDER_MODE_SYSMEM;
    rp.color_count = 0;
    rp.has_depth_stencil = 1;
    rp.sample_count = 4;
    rp.render_width = 256;
    rp.render_height = 256;
    rp.depth_stencil.va = kDepthVa;
    rp.depth_stencil.size_bytes = dl.total_bo_bytes;
    rp.depth_stencil.width = 256;
    rp.depth_stencil.height = 256;
    rp.depth_stencil.stride_bytes = dl.pixel_pitch;
    rp.depth_stencil.array_pitch_bytes = dl.layer_size;
    rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp.depth_stencil.load_action = NM_LOAD_ACTION_LOAD;
    rp.depth_stencil.store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
    NmRenderPassAttachmentDesc dst{};
    dst.va = kDsDstVa;
    dst.size_bytes = dlr.total_bo_bytes;
    dst.width = 256;
    dst.height = 256;
    dst.stride_bytes = dlr.pixel_pitch;
    dst.array_pitch_bytes = dlr.layer_size;
    dst.pixel_format = NM_FMT_DEPTH32_FLOAT;
    dst.layout = NM_LAYOUT_TILED_6_3;
    dst.store_action = NM_STORE_ACTION_STORE;
    std::vector<uint8_t> payload;
    const uint32_t rp_off = static_cast<uint32_t>(payload.size());
    payload.resize(payload.size() + sizeof(rp));
    std::memcpy(payload.data() + rp_off, &rp, sizeof(rp));
    const uint32_t dst_off = static_cast<uint32_t>(payload.size());
    payload.resize(payload.size() + sizeof(dst));
    std::memcpy(payload.data() + dst_off, &dst, sizeof(dst));
    std::vector<NmCommandRecord> cmds;
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BEGIN_PASS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 0;
        c.resource_count = 2;
        c.payload_offset = rp_off;
        c.payload_bytes = sizeof(rp) + sizeof(dst);
        c.inline_args[0] = 1;
        c.inline_args[1] = 1;
        c.inline_args[2] = NM_BEGIN_PASS_FLAG_HAS_DEPTH_RESOLVE;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_END_PASS;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.pass_id = 1;
        c.inline_args[0] = 1;
        cmds.push_back(c);
    }
    std::vector<NmRelocEntry> rels = {NmRelocEntry{0, 0, 0, kDepthVa, 2, 0},
                                      NmRelocEntry{0, 1, 0, kDsDstVa, 2, 0}};
    const std::vector<uint8_t> batch = build_batch(cmds, ress, rels, payload);
    for (uint32_t chip : {kA840, kA740}) {
        const bool gen8 = chip == kA840;
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(chip, gen8, batch, &words);
        const bool want_ok = ds_on && gen8;
        if (!want_ok) {
            CHECK(st == NM_EMIT_ERR_UNSUPPORTED_FEATURE,
                  "dsres %s: rc=%d, want UNSUPPORTED_FEATURE (%s)", gen8 ? "A840" : "A740",
                  static_cast<int>(st), gen8 ? "NM_A840_DSRESOLVE=0" : "A7XX never DS-resolves");
            continue;
        }
        CHECK(st == NM_EMIT_OK && !words.empty(), "dsres A840: emit rc=%d [%s]", static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        const auto regs = reg_writes(words);
        bool src_ok = false;
        for (const auto &r : regs) {
            if (r.first == 0xb2c0u && (r.second & 0xC000u) == (2u << 14) && (r.second & 0x40000u) == 0u) src_ok = true;
        }
        CHECK(src_ok, "dsres A840: no SRC_TEXTURE_INFO with samples=4x && !samples_average");
        bool dst_ok = false;
        for (const auto &r : regs) {
            if (r.first == 0x8c18u && r.second == static_cast<uint32_t>(kDsDstVa)) dst_ok = true;
            if (r.first == 0x8c19u && r.second == static_cast<uint32_t>(kDsDstVa >> 32)) dst_ok = dst_ok || false;
        }
        bool dst_hi = false;
        for (const auto &r : regs) {
            if (r.first == 0x8c19u && r.second == static_cast<uint32_t>(kDsDstVa >> 32)) dst_hi = true;
        }
        CHECK(dst_ok && dst_hi, "dsres A840: resolve dst VA not written to RB_A2D_DEST_BUFFER_BASE");
        unsigned blits = 0;
        for (const Op &op : decode_pkt7(words)) {
            if (op.opcode == CP_BLIT) ++blits;
        }
        CHECK(blits >= 1u, "dsres A840: no CP_BLIT in stream (blits=%u)", blits);
        std::printf("%-30s blits=%u src_ok=%d dst_ok=%d\n", "A840 DS resolve", blits, src_ok ? 1 : 0,
                    dst_ok ? 1 : 0);
    }
}

// NM_A840_PERFCTR (default ON gen8, NM_A840_PERFCTR=0 turns it off):
// A829 must never program a selector. A840 retains the full catalogue;
// off (and any A7XX emit) rejects the command.
void test_perfctr(bool perf_on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA740 = 0x43050a01u;
    constexpr uint64_t kPerfVa = 0x0000000112000000ULL;
    std::vector<NmResourceDescriptor> ress = {make_res(5, NM_RES_BUFFER, kPerfVa, 4096)};
    NmCommandRecord c{};
    c.opcode = NM_CMD_SAMPLE_PERF_COUNTERS;
    c.resource_start = 0;
    c.resource_count = 1;
    c.inline_args[0] = kPerfVa;
    std::vector<NmCommandRecord> cmds = {c};
    std::vector<NmRelocEntry> rels = {NmRelocEntry{0, 0, 0, kPerfVa, 2, 0}};
    const std::vector<uint8_t> batch = build_batch(cmds, ress, rels, {});
    static constexpr uint32_t kWantSel[][2] = {
        {0x8d1u, 1u}, {0x8d2u, 3u}, {0x441u, 1u}, {0x9e30u, 1u}, {0x9690u, 1u},
        {0x8710u, 1u}, {0x8720u, 1u}, {0x0e20u, 1u}, {0x8e10u, 1u}, {0x8730u, 1u}};
    static constexpr uint32_t kWantCtr[] = {0x8e7u, 0x1b2u, 0x1b4u, 0x1ccu, 0x1d4u,
                                            0x200u, 0x216u, 0x21eu, 0x226u, 0x29eu, 0x2b2u};
    for (uint32_t chip : {NM_ADRENO829_CHIP_ID, kA840, kA740}) {
        const bool gen8 = chip != kA740;
        const bool a829 = chip == NM_ADRENO829_CHIP_ID;
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(chip, gen8, batch, &words);
        if (!perf_on || !gen8) {
            // The separate A7XX emitter has no such opcode; the gen8 switch
            // rejects a known operation. Neither rejection may leave a stream.
            const auto expected = gen8 ? NM_EMIT_ERR_UNSUPPORTED_FEATURE : NM_EMIT_ERR_INVALID_COMMAND_OPCODE;
            CHECK(st == expected && words.empty(), "perfctr 0x%x: rc=%d, want %d", chip, int(st), int(expected));
            continue;
        }
        CHECK(st == NM_EMIT_OK && !words.empty(), "perfctr 0x%x: emit rc=%d [%s]", chip, static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        const auto regs = reg_writes(words);
        if (a829) {
            auto timestamp = c;
            timestamp.opcode = NM_CMD_WRITE_TIMESTAMP;
            std::vector<uint32_t> control;
            CHECK(emit(chip, true, build_batch({timestamp}, ress, rels, {}), &control) == NM_EMIT_OK,
                  "perfctr A829: timestamp control");
            CHECK(regs == reg_writes(control), "perfctr A829: unexpected register write");
        } else {
            for (const auto &w : kWantSel) {
                bool found = false;
                for (const auto &r : regs) found = found || (r.first == w[0] && r.second == w[1]);
                CHECK(found, "perfctr A840: select reg 0x%x = %u not in stream", w[0], w[1]);
            }
        }
        // CP_REG_TO_MEM reads in order: timestamp (CP_ALWAYS_ON_COUNTER 0x8e7), then catalogue.
        std::vector<std::pair<uint32_t, uint64_t>> reads;
        uint32_t previous = 0u, tails = 0u;
        for (size_t i = 0; i < words.size();) {
            const uint32_t w = words[i];
            if ((w >> 28) == 7u) {
                const uint32_t count = w & 0x7FFFu;
                const uint32_t opcode = (w >> 16) & 0x7Fu;
                if (opcode == CP_REG_TO_MEM && count == 3u && i + 3u < words.size()) {
                    if (a829 && reads.empty())
                        CHECK(previous == CP_WAIT_FOR_IDLE, "perfctr A829: no idle wait before sampling");
                    CHECK((words[i + 1u] >> 18u) == ((1u << 12u) | 2u), "perfctr: expected atomic 64-bit read");
                    reads.emplace_back(words[i + 1u] & 0x3FFFFu,
                                       words[i + 2u] | (static_cast<uint64_t>(words[i + 3u]) << 32));
                } else if (a829 && opcode == CP_MEM_WRITE && count == 22u && i + count < words.size()) {
                    ++tails;
                    const uint64_t dst = words[i + 1] | (uint64_t(words[i + 2]) << 32);
                    CHECK(dst == kPerfVa + 8u, "perfctr A829: wrong unavailable offset");
                    for (size_t j = i + 3; j <= i + count; ++j)
                        CHECK(words[j] == UINT32_MAX, "perfctr A829: unavailable value not marked");
                }
                previous = opcode;
                i += 1u + count;
            } else if ((w >> 28) == 4u) {
                i += 1u + (w & 0x7Fu);
            } else {
                i += 1u;
            }
        }
        if (a829) {
            CHECK(reads.size() == 1u && reads[0].first == 0x8e7u && reads[0].second == kPerfVa,
                  "perfctr A829: only the always-on timer is available");
            CHECK(tails == 1u, "perfctr A829: missing unavailable slots");
            continue;
        }
        CHECK(reads.size() == sizeof(kWantCtr) / sizeof(kWantCtr[0]),
              "perfctr A840: %zu REG_TO_MEM reads, want %zu", reads.size(),
              sizeof(kWantCtr) / sizeof(kWantCtr[0]));
        for (size_t i = 0; i < reads.size() && i < sizeof(kWantCtr) / sizeof(kWantCtr[0]); ++i) {
            CHECK(reads[i].first == kWantCtr[i] && reads[i].second == kPerfVa + 8ull * i,
                  "perfctr A840: read %zu reg=0x%x dst=0x%llx, want reg=0x%x dst=+8*%zu", i, reads[i].first,
                  static_cast<unsigned long long>(reads[i].second), kWantCtr[i], i);
        }
        std::printf("%-30s selects=%zu reads=%zu first=0x%x last=0x%x\n", "A840 perfctr sample", regs.size(),
                    reads.size(), reads.empty() ? 0u : reads.front().first,
                    reads.empty() ? 0u : reads.back().first);
    }
}

// NM_A840_LRZ_DIR (default OFF, caller sets NM_A840_LRZ_DIR=1 for the -on
// mode): a valid A840 sysmem LRZ pass whose depth is NOT kept for reuse (store DONT_CARE) ends
// with Turnip's tu_lrz_tiling_end shape — CNTL enable + CNTL2 (disable_on_wrong_dir | fc) held
// through LRZ_FLUSH_INVALIDATE, then both controls reset — instead of the pre-existing
// disable-then-flush sequence. A LESS -> GREATER direction change with depth write invalidates
// LRZ in the per-draw update on both settings: the second draw's CNTL is 0 and no enable-flush
// follows. The A740 stream never changes (the switch is gen8-only).
struct LrzEndShape {
    bool saw_flush = false;
    uint32_t cntl_before = ~0u, cntl2_before = ~0u; // last writes before the (last) flush
    uint32_t cntl_after = ~0u, cntl2_after = ~0u;   // first writes after it
};

LrzEndShape lrz_end_shape(const std::vector<uint32_t> &words) {
    LrzEndShape out{};
    uint32_t last_cntl = ~0u, last_cntl2 = ~0u;
    bool flushed = false;
    for (size_t i = 0; i < words.size();) {
        const uint32_t w = words[i];
        if ((w >> 28) == 7u) {
            const uint32_t count = w & 0x7FFFu;
            const uint32_t opcode = (w >> 16) & 0x7Fu;
            if (opcode == CP_EVENT_WRITE7 && count > 0u && i + 1u < words.size()) {
                const uint32_t ev = (words[i + 1u] & CP_EVENT_WRITE7_0_EVENT__MASK) >> CP_EVENT_WRITE7_0_EVENT__SHIFT;
                if (ev == LRZ_FLUSH_INVALIDATE) {
                    out.saw_flush = true;
                    out.cntl_before = last_cntl;
                    out.cntl2_before = last_cntl2;
                    out.cntl_after = ~0u;
                    out.cntl2_after = ~0u;
                    flushed = true;
                }
            } else if (opcode == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t j = 0; j + 1u < count && i + 2u + j < words.size(); j += 2u) {
                    const uint32_t reg = words[i + 1u + j], val = words[i + 2u + j];
                    if (reg == kRegLrzCntl) last_cntl = val;
                    if (reg == kRegLrzCntl2) last_cntl2 = val;
                }
            }
            i += 1u + count;
        } else if ((w >> 28) == 4u) {
            const uint32_t count = w & 0x7Fu;
            const uint32_t base = ((w >> 8) & 0x7FFFFu);
            for (uint32_t j = 0; j < count && i + 1u + j < words.size(); ++j) {
                const uint32_t reg = base + j, val = words[i + 1u + j];
                if (reg == kRegLrzCntl) last_cntl = val;
                if (reg == kRegLrzCntl2) last_cntl2 = val;
            }
            i += 1u + count;
        } else {
            i += 1u;
        }
        if (flushed) {
            if (out.cntl_after == ~0u && last_cntl != out.cntl_before) out.cntl_after = last_cntl;
            if (out.cntl2_after == ~0u && last_cntl2 != out.cntl2_before) out.cntl2_after = last_cntl2;
        }
    }
    return out;
}

void test_lrz_dir(bool dir_on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA740 = 0x43050a01u;
    constexpr uint32_t kA840Scratch = 4u << 20, kUpstreamScratch = 2u << 20;
    constexpr uint32_t kCntlEnable = A8XX_GRAS_LRZ_CNTL_ENABLE;
    constexpr uint32_t kDirLE = A8XX_GRAS_LRZ_CNTL_DIR(LRZ_DIR_LE);
    // Case 1: valid LRZ, depth discarded at store (slot not kept).
    {
        Pass p{NM_RENDER_MODE_SYSMEM, 1024, 768, 3, NM_LOAD_ACTION_CLEAR, false, true};
        p.depth_store = NM_STORE_ACTION_DONT_CARE;
        LrzScratch lrz(kA840Scratch);
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(kA840, true, make_batch(p), &words, &lrz);
        CHECK(st == NM_EMIT_OK && !words.empty(), "lrzdir discard: emit rc=%d [%s]", static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        const LrzEndShape e = lrz_end_shape(words);
        const LrzStream s(words);
        const bool flush_first = e.saw_flush && (e.cntl_before & kCntlEnable) != 0u && e.cntl2_before == 3u;
        CHECK(dir_on ? flush_first : (!flush_first && e.cntl_before == 0u && e.cntl2_before == 0u),
              "lrzdir discard: flush shape cntl_before=0x%x cntl2_before=0x%x, want %s", e.cntl_before,
              e.cntl2_before, dir_on ? "enable+cntl2=3 held through flush" : "controls 0 before flush");
        // With the switch on the reset follows the flush; with it off the controls are already
        // 0 before the flush (asserted above) and nothing rewrites them after it.
        CHECK((!dir_on || (e.cntl_after == 0u && e.cntl2_after == 0u)) && s.last(kRegLrzCntl) == 0u &&
                  s.last(kRegLrzCntl2) == 0u,
              "lrzdir discard: controls reset (cntl_after=0x%x cntl2_after=0x%x)", e.cntl_after, e.cntl2_after);
        CHECK(s.wrote_bits(kRegLrzCntl, kCntlEnable | kDirLE | A8XX_GRAS_LRZ_CNTL_DIR_WRITE),
              "lrzdir discard: a LESS draw writes dir=LE with dir_write (Turnip gpu_dir_tracking && z_write)");
        CHECK(lrz.tracker.slots[0].valid == 0u,
              "lrzdir discard: slot not kept (valid=%u) on either setting", lrz.tracker.slots[0].valid);
        std::printf("%-30s cntl_before_flush=0x%x cntl2=0x%x after=0x%x/0x%x\n", "A840 LRZ dir, discard store",
                    e.cntl_before, e.cntl2_before, e.cntl_after, e.cntl2_after);
    }
    // Case 2: direction change LESS -> GREATER with depth write invalidates LRZ (either setting).
    {
        Pass p{NM_RENDER_MODE_SYSMEM, 1024, 768, 3, NM_LOAD_ACTION_CLEAR, false, true};
        p.depth_compare_after_first = NM_COMPARE_GREATER;
        LrzScratch lrz(kA840Scratch);
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(kA840, true, make_batch(p), &words, &lrz);
        CHECK(st == NM_EMIT_OK && !words.empty(), "lrzdir dirchange: emit rc=%d [%s]", static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        const LrzStream s(words);
        const LrzEndShape e = lrz_end_shape(words);
        CHECK(s.wrote_bits(kRegLrzCntl, kCntlEnable | kDirLE) && s.last(kRegLrzCntl) == 0u &&
                  e.saw_flush && e.cntl_before == 0u && e.cntl2_before == 0u,
              "lrzdir dirchange: LESS draw enables, GREATER draw disables to 0 and the flush is not "
              "enable-held (cntl_before=0x%x)",
              e.cntl_before);
        std::printf("%-30s dirchange: last cntl=0x%x flushes=%u\n", "A840 LRZ dir, LESS->GREATER",
                    s.last(kRegLrzCntl), s.flushes);
    }
    // Case 3: the A740 stream is the pre-existing sequence with the switch set or not.
    {
        Pass p{NM_RENDER_MODE_SYSMEM, 1024, 768, 3, NM_LOAD_ACTION_CLEAR, false, true};
        p.depth_store = NM_STORE_ACTION_DONT_CARE;
        LrzScratch lrz(kUpstreamScratch);
        std::vector<uint32_t> plain, words;
        NmEmitStatus st = emit(kA740, false, make_batch(p), &plain);
        st = emit(kA740, false, make_batch(p), &words, &lrz);
        const LrzEndShape e = lrz_end_shape(words);
        const LrzStream s(words);
        // GRAS_LRZ_CNTL's offset differs on A7XX, so only the shared CNTL2 reset is read here;
        // byte-identity of the A740 stream across the switch is proven by the modes' prints.
        CHECK(st == NM_EMIT_OK && e.saw_flush && s.clears == 1u && s.last(kRegLrzCntl2) == 0u,
              "lrzdir A740: rc=%d cntl2_before=0x%x clears=%u, want the pre-existing sequence",
              static_cast<int>(st), e.cntl2_before, s.clears);
        std::printf("%-30s A740 cntl2_before_flush=0x%x (unchanged)\n", "A740 LRZ dir", e.cntl2_before);
    }
}

// Clear extent of a sysmem pass whose render area is smaller than its targets. nm-gpubench's
// pass_fusion_matrix renders a 31 x 29 area (renderTargetWidth/Height, viewport and scissor) of 64 x 64 targets:
// pass 1 Clear + Store, pass 2 Load + Store, over a sentinel. Pixels outside the 32 x 32 tile "halo" must keep the
// sentinel; halo pixels may hold the sentinel or the clear colour. The checks below read the A2D clear rectangles
// (GRAS_A2D_DEST_BR) and the draw window (GRAS_SC_WINDOW_SCISSOR_BR) out of the emitted stream, mark the pixels of
// the 64 x 64 target the pass writes, and count them the way the scenario does. On the tablet
// the A840 sysmem passes cleared the whole target: 3072 wrong pixels and 125 halo clear-colour pixels per
// combo, 24576 and 1000 over the 8 combos.
struct HaloCount {
    unsigned far = 0, halo_clear = 0;
};

HaloCount model_halo(uint32_t clr_x1, uint32_t clr_y1, uint32_t win_x1, uint32_t win_y1) {
    constexpr uint32_t S = 64, RW = 31, RH = 29, HALO = 32;
    HaloCount c;
    for (uint32_t y = 0; y < S; ++y) {
        for (uint32_t x = 0; x < S; ++x) {
            const bool cleared = x <= clr_x1 && y <= clr_y1;
            const bool drawn = x <= win_x1 && y <= win_y1 && x < RW && y < RH; // full-screen draw, viewport/scissor RW x RH
            if (x < RW && y < RH) continue;                                     // inside: the blend result
            if (!(cleared || drawn)) continue;                                  // keeps the sentinel
            if (x < HALO && y < HALO) ++c.halo_clear; else ++c.far;
        }
    }
    return c;
}

// rules_on: the small-pass and compositor rules are on (a GMEM pass of this size goes to sysmem on the A840).
// area_on: NATIVE_METAL_DISABLE_A840_SYSMEM_CLEAR_AREA is not set.
void test_clear_area(bool rules_on, bool area_on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID;
    constexpr uint32_t G = NM_RENDER_MODE_GMEM, Y = NM_RENDER_MODE_SYSMEM, C = NM_LOAD_ACTION_CLEAR;
    // GMEM asked: the pass sets no viewport or scissor (render area 31 x 29 of 64 x 64 targets), so the A840 rules
    // may take it; the scissored one (pass_fusion_matrix's own shape) stays in GMEM.
    struct {
        const char *name;
        uint32_t chip;
        bool gen8;
        Pass pass;
        bool scissored;
    } const cases[] = {
        {"A840 linear, GMEM asked", kA840, true, {G, 31, 29, 1, C, false, false, false, 64, 64}, false},
        {"A840 UBWC, GMEM asked", kA840, true, {G, 31, 29, 1, C, true, false, false, 64, 64}, false},
        {"A840 linear+depth, GMEM asked", kA840, true, {G, 31, 29, 1, C, false, true, false, 64, 64}, false},
        {"A840 UBWC+depth, GMEM asked", kA840, true, {G, 31, 29, 1, C, true, true, false, 64, 64}, false},
        {"A840 scissored, GMEM asked", kA840, true, {G, 31, 29, 1, C, false, false, false, 64, 64}, true},
        {"A840 linear, sysmem asked", kA840, true, {Y, 31, 29, 1, C, false, false, false, 64, 64}, true},
        {"A840 linear+depth, sysmem asked", kA840, true, {Y, 31, 29, 1, C, false, true, false, 64, 64}, true},
        // WindowServer on the A840 asks every pass in sysmem (NATIVE_METAL_FORCE_SYSMEM's
        // shape), scissored UBWC compositor passes included: they keep the render-area clear.
        {"A840 UBWC, sysmem asked", kA840, true, {Y, 31, 29, 1, C, true, false, false, 64, 64}, true},
        {"A840 UBWC+depth, sysmem asked", kA840, true, {Y, 31, 29, 1, C, true, true, false, 64, 64}, true},
        // NM_A840_D24S8 / NM_A840_UBWC_DEPTH shapes: packed D24S8 (combined stencil clear) and
        // UBWC D32F depth must emit cleanly in both modes (the "off" run exercises the GMEM path).
        {"A840 D24S8 depth, sysmem asked", kA840, true, {Y, 31, 29, 1, C, false, true, false, 64, 64, NM_FMT_DEPTH24_STENCIL8, false}, true},
        {"A840 D24S8 depth, GMEM asked", kA840, true, {G, 31, 29, 1, C, false, true, false, 64, 64, NM_FMT_DEPTH24_STENCIL8, false}, false},
        {"A840 UBWC depth, sysmem asked", kA840, true, {Y, 31, 29, 1, C, false, true, false, 64, 64, NM_FMT_DEPTH32_FLOAT, true}, true},
        {"A840 UBWC depth, GMEM asked", kA840, true, {G, 31, 29, 1, C, false, true, false, 64, 64, NM_FMT_DEPTH32_FLOAT, true}, false},
        {"A840 64x64 full area", kA840, true, {Y, 64, 64, 1, C}, true},
        {"A830 linear, sysmem asked", kA830, true, {Y, 31, 29, 1, C, false, false, false, 64, 64}, true},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        nm_pm4_a740_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(k.chip, k.gen8, make_batch(k.pass, k.scissored), &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        NmPm4PassEmitStats ps{};
        if (k.gen8) nm_pm4_a8xx_get_pass_emit_stats(&ps); else nm_pm4_a740_get_pass_emit_stats(&ps);
        // The 31x29 depth pass with a UBWC colour target is not a compositor pass (it has depth); the small-pass
        // rule takes it.
        const bool sysmem = k.pass.mode == Y || (rules_on && k.chip == kA840 && !k.scissored);
        CHECK(ps.sysmem_emitted == (sysmem ? 1u : 0u) && ps.gmem_emitted == (sysmem ? 0u : 1u),
              "%s: gmem=%llu sysmem=%llu, want %s", k.name, static_cast<unsigned long long>(ps.gmem_emitted),
              static_cast<unsigned long long>(ps.sysmem_emitted), sysmem ? "sysmem" : "GMEM");
        if (!sysmem) {
            std::printf("%-34s GMEM (%s)\n", k.name, k.scissored ? "scissored" : "the rules are off");
            continue;
        }
        // A8XX: GRAS_A2D_DEST_BR 0x8506, GRAS_SC_WINDOW_SCISSOR_BR 0x8236; A7XX: 0x8406, 0x80f1 (a6xx.xml).
        const uint32_t reg_dest_br = k.gen8 ? 0x8506u : 0x8406u, reg_win_br = k.gen8 ? 0x8236u : 0x80f1u;
        const auto regs = reg_writes(words);
        std::vector<uint32_t> clears;
        size_t last_clear = 0;
        for (size_t i = 0; i < regs.size(); ++i) {
            if (regs[i].first == reg_dest_br) {
                clears.push_back(regs[i].second);
                last_clear = i;
            }
        }
        uint32_t win = ~0u;
        for (size_t i = last_clear; i < regs.size() && win == ~0u; ++i) {
            if (regs[i].first == reg_win_br) win = regs[i].second;
        }
        const uint32_t tw = k.pass.tw ? k.pass.tw : k.pass.w, th = k.pass.th ? k.pass.th : k.pass.h;
        const bool clipped = area_on && k.chip == kA840;
        const uint32_t want_x1 = (clipped ? std::min(k.pass.w, tw) : tw) - 1u;
        const uint32_t want_y1 = (clipped ? std::min(k.pass.h, th) : th) - 1u;
        const uint32_t want_br = want_x1 | (want_y1 << 16);
        bool rects_ok = clears.size() == (k.pass.depth ? 2u : 1u);
        for (uint32_t v : clears) rects_ok = rects_ok && v == want_br;
        const uint32_t win_want = (k.pass.w - 1u) | ((k.pass.h - 1u) << 16);
        CHECK(rects_ok && win == win_want,
              "%s: %zu A2D clear(s), first DEST_BR=0x%08x, window BR=0x%08x; want %u clear(s) to 0x%08x (%s), window "
              "0x%08x", k.name, clears.size(), clears.empty() ? 0u : clears[0], win, k.pass.depth ? 2u : 1u, want_br,
              clipped ? "the render area" : "the whole target", win_want);
        if (tw == 64u && th == 64u && k.pass.w == 31u && k.pass.h == 29u && !clears.empty() && win != ~0u) {
            const HaloCount h = model_halo(clears[0] & 0x3FFFu, (clears[0] >> 16) & 0x3FFFu, win & 0x3FFFu,
                                           (win >> 16) & 0x3FFFu);
            const unsigned want_far = clipped ? 0u : 3072u, want_halo = clipped ? 0u : 125u;
            CHECK(h.far == want_far && h.halo_clear == want_halo,
                  "%s: pass_fusion_matrix model: wrong %u px beyond the halo, %u halo clear-colour px; want %u, %u",
                  k.name, h.far, h.halo_clear, want_far, want_halo);
            std::printf("%-34s sysmem clear BR=(%u,%u) window BR=(%u,%u): beyond-halo wrong=%u halo_clear=%u%s\n",
                        k.name, clears[0] & 0x3FFFu, (clears[0] >> 16) & 0x3FFFu, win & 0x3FFFu, (win >> 16) & 0x3FFFu,
                        h.far, h.halo_clear, clipped ? "" : " (whole target cleared: the ubpx1 failure)");
        } else {
            std::printf("%-34s sysmem clear BR=0x%08x window BR=0x%08x\n", k.name, clears.empty() ? 0u : clears[0],
                        win);
        }
    }
    if (!g_fail) std::printf("PASS: A840 D24S8 + UBWC-depth pass modes and combined clears (batch 1)\n");
}

// GMEM scissor-union clip (upstream; with NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP=1): a Load + Store
// GMEM pass whose draw is scissored to a 64 x 64 corner replays only the tiles that touch the scissor, so it writes
// GRAS_SC_WINDOW_SCISSOR_BR (one per replayed tile) fewer times than the same pass scissored to the whole target. With
// the switch both replay every tile. Checked on the A840, linear and UBWC (the clip widens to the UBWC block).
// 20 draws, not 1 -- a 1..3-draw pass over the whole 3392x2400 target now demotes to sysmem at the
// GMEM stage (few-draw demote, >=3 active tiles), which is the behaviour under test in test_fewdraw_demote.
void test_gmem_scissor_clip(bool clip_on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    struct {
        const char *name;
        uint32_t chip;
        bool gen8;
        Pass pass;
    } const cases[] = {
        {"A840 linear 3392x2400", kA840, true, {NM_RENDER_MODE_GMEM, 3392, 2400, 20, NM_LOAD_ACTION_LOAD}},
        {"A840 UBWC 3392x2400", kA840, true, {NM_RENDER_MODE_GMEM, 3392, 2400, 20, NM_LOAD_ACTION_LOAD, true}},
    };
    const ScissorRect corner{0u, 0u, 64u, 64u};
    for (const auto &k : cases) {
        const uint32_t reg_win_br = k.gen8 ? 0x8236u : 0x80f1u;
        unsigned tiles[2] = {0u, 0u}; // [0] scissor = whole target, [1] scissor = 64 x 64 corner
        for (int i = 0; i < 2; ++i) {
            nm_pm4_a8xx_reset_pass_emit_stats();
            nm_pm4_a740_reset_pass_emit_stats();
            std::vector<uint32_t> words;
            // VSC BO in the config: with 20 draws and no BO the pre-VSC high-tile demote would
            // sysmem the whole-target case (base_high_tile_demote); with a BO it bins and stays GMEM.
            NmPm4EmitConfig cfg = live_cfg(k.chip);
            cfg.vsc_bo_va = 0x0000000126000000ULL;
            cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
            const std::vector<uint8_t> batch = make_batch(k.pass, true, i ? &corner : nullptr);
            NmPm4SegmentedResult r{};
            const NmEmitStatus st = nm_pm4_a8xx_emit_batch_inprocess_borrowed(batch.data(), batch.size(), kAsGen, &cfg, &r);
            if (st == NM_EMIT_OK && r.words) words.assign(r.words, r.words + r.word_count);
            nm_pm4_a8xx_release_borrowed();
            CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
                  k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
            NmPm4PassEmitStats ps{};
            if (k.gen8) nm_pm4_a8xx_get_pass_emit_stats(&ps); else nm_pm4_a740_get_pass_emit_stats(&ps);
            CHECK(ps.gmem_emitted == 1u && ps.sysmem_emitted == 0u, "%s: gmem=%llu sysmem=%llu, want GMEM", k.name,
                  static_cast<unsigned long long>(ps.gmem_emitted), static_cast<unsigned long long>(ps.sysmem_emitted));
            for (const auto &r : reg_writes(words)) {
                if (r.first == reg_win_br) ++tiles[i];
            }
        }
        CHECK(tiles[0] > 1u && (clip_on ? tiles[1] < tiles[0] : tiles[1] == tiles[0]),
              "%s: window writes whole-target scissor=%u, corner scissor=%u; want %s", k.name, tiles[0], tiles[1],
              clip_on ? "fewer with the corner scissor" : "the same (clip off)");
        std::printf("%-30s tiles replayed: whole-target scissor %u, 64x64 corner scissor %u\n", k.name, tiles[0],
                    tiles[1]);
    }
}

// nm-a840-lateframe: few-draw GMEM demote. A GMEM-asked A840 pass with 1..3 draws over >=3 active
// tiles falls back to sysmem at the GMEM stage when the early rules cannot take it (scissored passes, and
// fb-fetch passes with 0/1 barriers that the pre-VSC fb guard's draws>=4 clause misses). Controls that must
// stay GMEM: >=4 draws, <3 active tiles (small target, or a 64x64 corner scissor), the A830 (chip gate), and
// every case with NATIVE_METAL_DISABLE_A840_FEWDRAW_DEMOTE=1 (on=false here). The fb-fetch demote is counted
// in fb_sysmem (g_fb_guard_sysmem_demoted), the non-fb demote in a840_fewdraw_sysmem; the 20-draw control
// (VSC BO in the config) also proves the HW-VSC bin counter moves, the kept few-draw GMEM controls the
// nonbin counter.
void test_fewdraw_demote(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID;
    const uint32_t G = NM_RENDER_MODE_GMEM, L = NM_LOAD_ACTION_LOAD;
    struct FDCase {
        const char *name;
        uint32_t chip;
        Pass pass;
        bool fb_fetch;
        const ScissorRect *scissor_rect; // null: whole-target scissor
        bool want_sysmem_when_on;
        bool want_fb_count; // counted as fb_sysmem rather than a840_fewdraw
        bool want_bin;      // kept GMEM and VSC-eligible (BO in cfg, >=3 tiles, >=4 draws)
    };
    Pass fbpass{G, 3392, 2400, 2, L};
    const ScissorRect corner{0u, 0u, 64u, 64u};
    const FDCase cases[] = {
        {"A840 scis 3392x2400 2dr", kA840, {G, 3392, 2400, 2, L}, false, nullptr, true, false, false},
        {"A840 scis 3392x2400 20dr", kA840, {G, 3392, 2400, 20, L}, false, nullptr, false, false, true},
        {"A840 scis 256x256 2dr", kA840, {G, 256, 256, 2, L}, false, nullptr, false, false, false},
        {"A840 scis 3392x2400 2dr corner", kA840, {G, 3392, 2400, 2, L}, false, &corner, false, false, false},
        {"A840 scis 3392x2400 2dr fb", kA840, fbpass, true, nullptr, true, true, false},
        {"A830 scis 3392x2400 2dr", kA830, {G, 3392, 2400, 2, L}, false, nullptr, false, false, false},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        nm_pm4_a740_reset_pass_emit_stats();
        Pass p = k.pass;
        if (k.fb_fetch) p.fb_fetch = true;
        const uint64_t few0 = nm_pm4_a8xx_get_a840_fewdraw_sysmem();
        const uint64_t bin0 = nm_pm4_a8xx_get_hw_vsc_passes();
        const uint64_t nonbin0 = nm_pm4_a8xx_get_hw_vsc_nonvsc_gmem();
        NmPm4FbGuardStats fb0{};
        nm_pm4_a8xx_get_fb_guard_stats(&fb0);
        std::vector<uint32_t> words;
        // VSC BO in the config (as the live ffi path allocates): the 20-draw control then bins
        // instead of taking the pre-VSC high-tile demote a BO-less config would give it.
        NmPm4EmitConfig cfg = live_cfg(k.chip);
        cfg.vsc_bo_va = 0x0000000126000000ULL;
        cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
        const std::vector<uint8_t> batch = make_batch(p, true, k.scissor_rect);
        NmPm4SegmentedResult r{};
        const NmEmitStatus st = nm_pm4_a8xx_emit_batch_inprocess_borrowed(batch.data(), batch.size(), kAsGen, &cfg, &r);
        if (st == NM_EMIT_OK && r.words) words.assign(r.words, r.words + r.word_count);
        nm_pm4_a8xx_release_borrowed();
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        NmPm4FbGuardStats fb1{};
        nm_pm4_a8xx_get_fb_guard_stats(&fb1);
        const bool want_sysmem = on && k.want_sysmem_when_on;
        const uint64_t few_d = nm_pm4_a8xx_get_a840_fewdraw_sysmem() - few0;
        const uint64_t fb_d = fb1.sysmem_demoted - fb0.sysmem_demoted;
        const uint64_t bin_d = nm_pm4_a8xx_get_hw_vsc_passes() - bin0;
        const uint64_t nonbin_d = nm_pm4_a8xx_get_hw_vsc_nonvsc_gmem() - nonbin0;
        const bool want_bin = !want_sysmem && k.want_bin;
        const bool want_nonbin = !want_sysmem && !k.want_bin;
        CHECK(ps.gmem_emitted == (want_sysmem ? 0u : 1u) && ps.sysmem_emitted == (want_sysmem ? 1u : 0u) &&
                  few_d == (want_sysmem && !k.want_fb_count ? 1u : 0u) &&
                  fb_d == (want_sysmem && k.want_fb_count ? 1u : 0u) &&
                  bin_d == (want_bin ? 1u : 0u) && nonbin_d == (want_nonbin ? 1u : 0u),
              "%s: gmem=%llu sysmem=%llu fewdraw_d=%llu fb_d=%llu bin_d=%llu nonbin_d=%llu, want %s",
              k.name, static_cast<unsigned long long>(ps.gmem_emitted),
              static_cast<unsigned long long>(ps.sysmem_emitted), static_cast<unsigned long long>(few_d),
              static_cast<unsigned long long>(fb_d), static_cast<unsigned long long>(bin_d),
              static_cast<unsigned long long>(nonbin_d), want_sysmem ? "sysmem by few-draw demote" : "GMEM");
        std::printf("%-32s gmem=%llu sysmem=%llu fewdraw_d=%llu fb_d=%llu bin_d=%llu nonbin_d=%llu\n", k.name,
                    static_cast<unsigned long long>(ps.gmem_emitted),
                    static_cast<unsigned long long>(ps.sysmem_emitted), static_cast<unsigned long long>(few_d),
                    static_cast<unsigned long long>(fb_d), static_cast<unsigned long long>(bin_d),
                    static_cast<unsigned long long>(nonbin_d));
    }
}

// Static cost-model demote (NM_A840_AUTOTUNE_LEARN=1, default OFF). A non-binned
// A840 GMEM pass over >=3 active tiles whose replay estimate (draws x active-tile bytes) beats sysmem
// traffic (ops x active-tile bytes + fb-fetch readback) by the Turnip 11/10 margin falls back to sysmem:
// scissored >=4-draw passes a BO-less config cannot bin, and fb-fetch >=4-draw passes on 3..4 tiles (the
// pre-existing fb guard's >4-tile hole). Binnable passes keep GMEM+VSC, 1..3-draw passes stay with the
// few-draw demote (learn counter decisive only), <3-tile and A830 passes are untouched, and with the
// switch unset (on=false) every case keeps its pre-learn stream (few-draw/fb-guard demotes unchanged).
void test_autotune_learn(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID;
    const uint32_t G = NM_RENDER_MODE_GMEM, L = NM_LOAD_ACTION_LOAD;
    struct LCase {
        const char *name;
        uint32_t chip;
        Pass pass;
        bool fb_fetch;
        bool vsc_bo;
        bool want_sysmem_on;   // learn-on expectation
        bool want_learn_on;    // counted by the cost-model demote with learn on
        bool want_sysmem_off;  // pre-existing demotes (few-draw / fb guard), learn off
        bool want_bin;         // kept GMEM and binnable (BO + fit) in both modes
    };
    Pass fb4{G, 3392, 2400, 4, L};
    Pass fb2{G, 3392, 2400, 2, L};
    const LCase cases[] = {
        {"A840 scis 3392x2400 4dr noBO", kA840, {G, 3392, 2400, 4, L}, false, false, true, true, false, false},
        {"A840 scis 3392x2400 4dr BO", kA840, {G, 3392, 2400, 4, L}, false, true, false, false, false, true},
        {"A840 scis 3392x2400 2dr BO", kA840, {G, 3392, 2400, 2, L}, false, true, true, false, true, false},
        {"A840 scis 3392x2400 4dr fb", kA840, fb4, true, true, true, true, false, false},
        {"A840 scis 3392x2400 2dr fb", kA840, fb2, true, true, true, false, true, false},
        {"A840 scis 256x256 20dr noBO", kA840, {G, 256, 256, 20, L}, false, false, false, false, false, false},
        {"A830 scis 3392x2400 4dr noBO", kA830, {G, 3392, 2400, 4, L}, false, false, false, false, false, false},
        {"A840 scis depth 3392x2400 20dr BO", kA840, {G, 3392, 2400, 20, L, false, true}, false, true, false, false, false, true},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        nm_pm4_a740_reset_pass_emit_stats();
        Pass p = k.pass;
        if (k.fb_fetch) p.fb_fetch = true;
        const uint64_t learn0 = nm_pm4_a8xx_get_a840_autotune_learn_sysmem();
        const uint64_t few0 = nm_pm4_a8xx_get_a840_fewdraw_sysmem();
        const uint64_t bin0 = nm_pm4_a8xx_get_hw_vsc_passes();
        const uint64_t nonbin0 = nm_pm4_a8xx_get_hw_vsc_nonvsc_gmem();
        NmPm4FbGuardStats fb0{};
        nm_pm4_a8xx_get_fb_guard_stats(&fb0);
        NmPm4EmitConfig cfg = live_cfg(k.chip);
        if (k.vsc_bo) {
            cfg.vsc_bo_va = 0x0000000126000000ULL;
            cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
        }
        const std::vector<uint8_t> batch = make_batch(p, true, nullptr);
        NmPm4SegmentedResult r{};
        const NmEmitStatus st = nm_pm4_a8xx_emit_batch_inprocess_borrowed(batch.data(), batch.size(), kAsGen, &cfg, &r);
        nm_pm4_a8xx_release_borrowed();
        CHECK(st == NM_EMIT_OK, "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        NmPm4FbGuardStats fb1{};
        nm_pm4_a8xx_get_fb_guard_stats(&fb1);
        const bool want_sysmem = on ? k.want_sysmem_on : k.want_sysmem_off;
        const uint64_t learn_d = nm_pm4_a8xx_get_a840_autotune_learn_sysmem() - learn0;
        const uint64_t few_d = nm_pm4_a8xx_get_a840_fewdraw_sysmem() - few0;
        const uint64_t fb_d = fb1.sysmem_demoted - fb0.sysmem_demoted;
        const uint64_t bin_d = nm_pm4_a8xx_get_hw_vsc_passes() - bin0;
        const uint64_t nonbin_d = nm_pm4_a8xx_get_hw_vsc_nonvsc_gmem() - nonbin0;
        const bool want_bin = !want_sysmem && k.want_bin;
        const bool want_nonbin = !want_sysmem && !k.want_bin;
        const bool want_learn = on && k.want_learn_on;
        CHECK(ps.gmem_emitted == (want_sysmem ? 0u : 1u) && ps.sysmem_emitted == (want_sysmem ? 1u : 0u) &&
                  learn_d == (want_learn ? 1u : 0u) &&
                  bin_d == (want_bin ? 1u : 0u) && nonbin_d == (want_nonbin ? 1u : 0u),
              "%s (%s): gmem=%llu sysmem=%llu learn_d=%llu few_d=%llu fb_d=%llu bin_d=%llu nonbin_d=%llu, want %s",
              k.name, on ? "learn-on" : "learn-off", static_cast<unsigned long long>(ps.gmem_emitted),
              static_cast<unsigned long long>(ps.sysmem_emitted), static_cast<unsigned long long>(learn_d),
              static_cast<unsigned long long>(few_d), static_cast<unsigned long long>(fb_d),
              static_cast<unsigned long long>(bin_d), static_cast<unsigned long long>(nonbin_d),
              want_sysmem ? "sysmem" : "GMEM");
        std::printf("%-32s %s gmem=%llu sysmem=%llu learn_d=%llu few_d=%llu fb_d=%llu bin_d=%llu nonbin_d=%llu\n",
                    k.name, on ? "learn-on " : "learn-off",
                    static_cast<unsigned long long>(ps.gmem_emitted),
                    static_cast<unsigned long long>(ps.sysmem_emitted), static_cast<unsigned long long>(learn_d),
                    static_cast<unsigned long long>(few_d), static_cast<unsigned long long>(fb_d),
                    static_cast<unsigned long long>(bin_d), static_cast<unsigned long long>(nonbin_d));
    }
}

// gen8 HW VSC binning (NM_A840_VSC, default on). A scissored 3392x2400 GMEM pass with
// 20 draws and a VSC BO in the live config: on the A840 with the switch on, the stream carries one
// BINNING_PASS (A8XX GRAS_SC_BIN_CNTL 0x8231 with render_mode BINNING_PASS, VPC_SO_OVERRIDE 0x9305,
// VSC_BIN_SIZE 0xc02, VSC_BINNING_START/END, one 5-dword CP_SET_BIN_DATA5_OFFSET per tile — A8XX
// inherits a7xx_gen3 has_abs_bin_mask) and its draws carry USE_VISIBILITY; with NM_A840_VSC=0 none of
// that and the draws carry IGNORE_VISIBILITY (the 95a61eb stream). The A740 on the A7XX instance keeps
// its HEAD binning in both modes (GRAS_SC_BIN_CNTL 0x80a1, 4-dword CP_SET_BIN_DATA5_OFFSET).
// vsc-on: the caller has set no NM_A840_VSC (or =1); vsc-off: only NM_A840_VSC=0. With a batch-dir the
// A840/A740 streams are also written there (a840-vsc.rd / a740-vsc.rd) for cffdump and the protect check.
constexpr uint64_t kVscVa = 0x0000000126000000ULL;

struct VscScan {
    unsigned bin_start = 0, bin_end = 0;
    unsigned bin_data5_4 = 0, bin_data5_5 = 0, bin_data5_other = 0;
    unsigned draw_use = 0, draw_not_use = 0;
    std::vector<std::pair<uint32_t, uint32_t>> regs;
    VscScan(const std::vector<uint32_t> &ib1, const std::vector<uint32_t> &ib2) : regs(reg_writes(ib1)) {
        auto scan7 = [&](const std::vector<uint32_t> &words) {
            for (size_t i = 0; i < words.size();) {
                const uint32_t w = words[i];
                if ((w >> 28) == 7u) {
                    const uint32_t count = w & 0x7FFFu;
                    const uint32_t opcode = (w >> 16) & 0x7Fu;
                    if (opcode == CP_EVENT_WRITE7 && count > 0u && i + 1u < words.size()) {
                        const uint32_t ev = (words[i + 1u] & CP_EVENT_WRITE7_0_EVENT__MASK) >>
                                            CP_EVENT_WRITE7_0_EVENT__SHIFT;
                        if (ev == VSC_BINNING_START) ++bin_start;
                        else if (ev == VSC_BINNING_END) ++bin_end;
                    } else if (opcode == CP_SET_BIN_DATA5_OFFSET) {
                        if (count == 4u) ++bin_data5_4;
                        else if (count == 5u) ++bin_data5_5;
                        else ++bin_data5_other;
                    } else if (opcode == CP_DRAW_INDX_OFFSET && count > 0u && i + 1u < words.size()) {
                        // CP_DRAW_INDX_OFFSET_0_VIS_CULL: bits 9:8, USE_VISIBILITY == 1.
                        if (((words[i + 1u] >> 8u) & 3u) == 1u) ++draw_use;
                        else ++draw_not_use;
                    }
                    i += 1u + count;
                } else if ((w >> 28) == 4u) {
                    i += 1u + (w & 0x7Fu);
                } else {
                    i += 1u;
                }
            }
        };
        scan7(ib1);
        scan7(ib2);
    }
    // BINNING_PASS == 1 in a6xx_render_mode; `shift` is the field's shift for that chip's register.
    bool wrote_binning(uint32_t reg, uint32_t shift) const {
        for (const auto &r : regs) {
            if (r.first == reg && ((r.second >> shift) & 7u) == 1u) return true;
        }
        return false;
    }
    bool wrote(uint32_t reg, uint32_t val) const {
        for (const auto &r : regs) {
            if (r.first == reg && r.second == val) return true;
        }
        return false;
    }
    bool wrote_any(uint32_t reg) const {
        for (const auto &r : regs) {
            if (r.first == reg) return true;
        }
        return false;
    }
};

// Check the chosen path and the actual VSC calls, not just a cost predicate.
void test_a829_gmem_cost(bool on) {
    const auto run = [&](const char *name, Pass pass, unsigned tiles, uint32_t chip = NM_ADRENO829_CHIP_ID,
                         const ScissorRect *rect = nullptr, bool barrier = false) {
        auto cfg = live_cfg(chip);
        cfg.vsc_bo_va = 0x126000000ULL;
        cfg.vsc_bo_bytes = 8u << 20;
        const auto batch = make_batch(pass, true, rect, barrier, 1);
        nm_pm4_a8xx_reset_pass_emit_stats();
        NmPm4SegmentedResult result{};
        const auto rc = nm_pm4_a8xx_emit_batch_inprocess_borrowed(batch.data(), batch.size(), kAsGen, &cfg, &result);
        CHECK(rc == NM_EMIT_OK, "%s: %s", name, nm_pm4_a8xx_last_error_detail());
        std::vector<uint32_t> ib;
        if (result.words) ib.assign(result.words, result.words + result.word_count);
        nm_pm4_a8xx_release_borrowed();
        const VscScan vsc(ib, {});
        NmPm4PassEmitStats stats{};
        nm_pm4_a8xx_get_pass_emit_stats(&stats);
        const unsigned bins = vsc.bin_data5_4 + vsc.bin_data5_5;
        std::printf("%s: GMEM=%llu sysmem=%llu bins=%u words=%zu\n", name, (unsigned long long)stats.gmem_emitted,
                    (unsigned long long)stats.sysmem_emitted, bins, ib.size());
        CHECK(stats.gmem_emitted == (tiles != 0) && stats.sysmem_emitted == (tiles == 0) &&
              (tiles == UINT32_MAX || bins == tiles), "%s: wrong route or bin count", name);
    };
    Pass p{NM_RENDER_MODE_GMEM, 2560, 1440, 9, NM_LOAD_ACTION_LOAD, true, true, true};
    p.depth_ubwc = true;
    p.color_fmt = NM_FMT_RGBA16_FLOAT;
    run("loaded HDR", p, on ? 0 : 45);
    run("other chip", p, UINT32_MAX, NM_ADRENO840_CHIP_ID);
    const ScissorRect corner{0, 0, 64, 64};
    run("corner", p, UINT32_MAX, NM_ADRENO829_CHIP_ID, &corner);
    Pass damage{NM_RENDER_MODE_GMEM, 2560, 1440, 24, NM_LOAD_ACTION_LOAD, true};
    damage.corners = true;
    run("missing reflection", damage, 15);
    damage.reflected = true;
    run("four corners", damage, on ? 4 : 15);
    damage.load = NM_LOAD_ACTION_CLEAR;
    run("clear outside corners", damage, 15);
    auto dense = p;
    dense.draws = 24;
    run("many draws", dense, 45);
    auto clear = p;
    clear.depth_load = false;
    run("cleared depth", clear, 45);
    auto bare = p;
    bare.ubwc = false;
    bare.color_fmt = NM_FMT_BGRA8_UNORM;
    run("linear colour", bare, UINT32_MAX);
    auto wide = p;
    wide.w = 3840;
    wide.h = 2160;
    wide.color_fmt = NM_FMT_RG16_FLOAT;
    wide.load = NM_LOAD_ACTION_DONT_CARE;
    wide.depth_store = NM_STORE_ACTION_DONT_CARE;
    wide.draws = 4;
    run("loaded depth only", wide, on ? 0 : 68);
    clear.fb_fetch = true;
    run("feedback replay guard", clear, 0, NM_ADRENO829_CHIP_ID, nullptr, true);
    NmPm4FbGuardStats fb{};
    nm_pm4_a8xx_get_fb_guard_stats(&fb);
    CHECK(fb.sysmem_demoted && fb.max_tiles_seen >= 45, "missing FB fallback accounting");
}

void test_vsc(bool on, const char *rd_dir) {
    constexpr uint32_t kA840 = 0x44050a31u, kA740 = 0x43050a01u;
    struct Case {
        const char *name;
        uint32_t chip;
        bool gen8;
        Pass pass;
        const char *rd_name;
    };
    // Scissored (no A840 sysmem rule takes it). The A740 case is smaller: at 3392x2400 the A740
    // planner/demote rules send it to sysmem, while 1024x768 with 20 draws lands in its VSC window
    // (2 tiles x >=16 draws, or >=3 tiles x >=4 draws, and not >4 tiles for the R6 demote).
    const Case cases[] = {
        {"A840 scissored GMEM 3392x2400", kA840, true, {NM_RENDER_MODE_GMEM, 3392, 2400, 20, NM_LOAD_ACTION_LOAD}, "a840-vsc.rd"},
        {"A740 scissored GMEM 1024x768", kA740, false, {NM_RENDER_MODE_GMEM, 1024, 768, 20, NM_LOAD_ACTION_LOAD}, "a740-vsc.rd"},
    };
    for (const auto &k : cases) {
        const std::vector<uint8_t> batch = make_batch(k.pass, true);
        NmPm4EmitConfig cfg = live_cfg(k.chip);
        cfg.vsc_bo_va = kVscVa;
        cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
        NmPm4SegmentedResult r{};
        const NmEmitStatus st = k.gen8
            ? nm_pm4_a8xx_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r)
            : nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r);
        CHECK(st == NM_EMIT_OK && r.words && r.word_count > 0u, "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        if (st != NM_EMIT_OK) continue;
        std::vector<uint32_t> ib1(r.words, r.words + r.word_count);
        std::vector<uint32_t> ib2;
        if (r.ib2_words && r.ib2_word_count > 0u) ib2.assign(r.ib2_words, r.ib2_words + r.ib2_word_count);
        if (rd_dir) {
            const std::string path = std::string(rd_dir) + "/" + k.rd_name;
            const NmEmitStatus wst = k.gen8 ? nm_pm4_a8xx_write_rd(&r, 0x0000000105000000ULL, path.c_str())
                                            : nm_pm4_a740_write_rd(&r, 0x0000000105000000ULL, path.c_str());
            CHECK(wst == NM_EMIT_OK, "%s: write_rd rc=%d", k.name, static_cast<int>(wst));
        }
        if (k.gen8) nm_pm4_a8xx_result_free(&r); else nm_pm4_a740_result_free(&r);
        const VscScan s(ib1, ib2);
        const bool want_vsc = !k.gen8 || on; // the A740 bins in both modes; gen8 only with the switch on
        const bool binning_regs = k.gen8 ? (s.wrote_binning(0x8231u, 11u) && s.wrote(0x9305u, 0u) &&
                                          s.wrote_any(0x0c02u) && !s.wrote_binning(0x80a1u, 18u))
                                         : (s.wrote_binning(0x80a1u, 18u) && s.wrote(0x9306u, 0u) &&
                                            s.wrote_any(0x0c02u));
        const bool bin_data = k.gen8 ? (s.bin_data5_5 >= 2u && s.bin_data5_4 == 0u)
                                     : (s.bin_data5_4 >= 2u && s.bin_data5_5 == 0u);
        CHECK(s.bin_start == (want_vsc ? 1u : 0u) && s.bin_end == (want_vsc ? 1u : 0u) &&
                  s.bin_data5_other == 0u && binning_regs == want_vsc && bin_data == want_vsc,
              "%s: binning start=%u end=%u data5(4)=%u data5(5)=%u other=%u regs=%d, want %s", k.name, s.bin_start,
              s.bin_end, s.bin_data5_4, s.bin_data5_5, s.bin_data5_other, binning_regs ? 1 : 0,
              want_vsc ? "one HW VSC binning pass" : "no binning (NM_A840_VSC=0)");
        CHECK(want_vsc ? (s.draw_use > 0u && s.draw_not_use == 0u) : (s.draw_use == 0u && s.draw_not_use > 0u),
              "%s: draws USE_VISIBILITY=%u other=%u, want %s", k.name, s.draw_use, s.draw_not_use,
              want_vsc ? "USE_VISIBILITY" : "IGNORE_VISIBILITY");
        std::printf("%-28s ib1=%u ib2=%u bin_start=%u bin_data5_4=%u bin_data5_5=%u draws_use=%u draws_other=%u\n",
                    k.name, static_cast<unsigned>(ib1.size()), static_cast<unsigned>(ib2.size()), s.bin_start,
                    s.bin_data5_4, s.bin_data5_5, s.draw_use, s.draw_not_use);
    }
}

// gen8 sysmem-first narrowing. With HW VSC on (no NM_A840_VSC in the environment) and a VSC BO in
// the live config, an unscissored A840 pass the GMEM stage will bin (>=3 tiles and >=4 draws) stays in GMEM and
// bins instead of going to sysmem by sysmem-first; few-draw, small and no-BO passes keep sysmem, and a
// VSC-candidate UBWC pass bins too (compositor exception, NM_A840_COMPOSITOR_VSC default on;
// compvsc-off below pins the pre-exception take). With NM_A840_VSC=0 (narrow-off) every A840 pass keeps
// the pre-narrowing stream (the candidate is false there, compositor ones included). The A740 keeps its HEAD
// GMEM+VSC stream in both modes.
void test_vsc_narrow(bool on, const char *rd_dir) {
    constexpr uint32_t kA840 = 0x44050a31u, kA740 = 0x43050a01u;
    constexpr uint32_t G = NM_RENDER_MODE_GMEM, L = NM_LOAD_ACTION_LOAD;
    struct Case {
        const char *name;
        uint32_t chip;
        bool gen8;
        Pass pass;
        bool vsc_bo;
        bool want_gmem_on;   // narrow-on expectation (the A740 bins in both modes)
        bool want_bin_on;
        bool want_first_on;  // counted by sysmem-first in narrow-on
        bool want_first_off; // counted by sysmem-first in narrow-off (NM_A840_VSC=0)
        const char *rd_name;
    };
    const Case cases[] = {
        {"A840 3392x2400 20 draws", kA840, true, {G, 3392, 2400, 20, L}, true, true, true, false, true, "narrow-a840-big.rd"},
        {"A840 3392x2400 9 draws", kA840, true, {G, 3392, 2400, 9, L}, true, true, true, false, true, "narrow-a840-9.rd"},
        {"A840 3392x2400 3 draws", kA840, true, {G, 3392, 2400, 3, L}, true, false, false, true, true, nullptr},
        {"A840 256x256 1 draw small", kA840, true, {G, 256, 256, 1, L}, true, false, false, false, false, nullptr},
        {"A840 UBWC 3392x2400 20 draws", kA840, true, {G, 3392, 2400, 20, L, true}, true, true, true, false, false, "narrow-a840-ubwc.rd"},
        {"A840 UBWC 3392x2400 20 draws no BO", kA840, true, {G, 3392, 2400, 20, L, true}, false, false, false, false, false, nullptr},
        {"A840 UBWC 256x256 1 draw small", kA840, true, {G, 256, 256, 1, L, true}, true, false, false, false, false, nullptr},
        {"A840 3392x2400 20 draws no BO", kA840, true, {G, 3392, 2400, 20, L}, false, false, false, true, true, nullptr},
        {"A840 depth 3392x2400 20 draws", kA840, true, {G, 3392, 2400, 20, NM_LOAD_ACTION_CLEAR, false, true}, true,
         true, true, false, true, "narrow-a840-depth.rd"},
        {"A740 1024x768 20 draws", kA740, false, {G, 1024, 768, 20, L}, true, true, true, false, false, "narrow-a740.rd"},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        nm_pm4_a740_reset_pass_emit_stats();
        const std::vector<uint8_t> batch = make_batch(k.pass, false);
        NmPm4EmitConfig cfg = live_cfg(k.chip);
        if (k.vsc_bo) {
            cfg.vsc_bo_va = kVscVa;
            cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
        }
        NmPm4SegmentedResult r{};
        const NmEmitStatus st = k.gen8
            ? nm_pm4_a8xx_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r)
            : nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r);
        CHECK(st == NM_EMIT_OK && r.words && r.word_count > 0u, "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        if (st != NM_EMIT_OK) continue;
        std::vector<uint32_t> ib1(r.words, r.words + r.word_count);
        std::vector<uint32_t> ib2;
        if (r.ib2_words && r.ib2_word_count > 0u) ib2.assign(r.ib2_words, r.ib2_words + r.ib2_word_count);
        if (rd_dir && k.rd_name) {
            const std::string path = std::string(rd_dir) + "/" + k.rd_name;
            const NmEmitStatus wst = k.gen8 ? nm_pm4_a8xx_write_rd(&r, 0x0000000105000000ULL, path.c_str())
                                            : nm_pm4_a740_write_rd(&r, 0x0000000105000000ULL, path.c_str());
            CHECK(wst == NM_EMIT_OK, "%s: write_rd rc=%d", k.name, static_cast<int>(wst));
            // The batch too, so the live-route test can replay it on either build (base vs new stream diff).
            const std::string bpath = path.substr(0, path.size() - 3u) + ".batch";
            std::FILE *bf = std::fopen(bpath.c_str(), "wb");
            CHECK(bf && std::fwrite(batch.data(), 1, batch.size(), bf) == batch.size(), "write %s", bpath.c_str());
            if (bf) std::fclose(bf);
        }
        if (k.gen8) nm_pm4_a8xx_result_free(&r); else nm_pm4_a740_result_free(&r);
        NmPm4PassEmitStats ps{};
        if (k.gen8) nm_pm4_a8xx_get_pass_emit_stats(&ps); else nm_pm4_a740_get_pass_emit_stats(&ps);
        NmPm4A840SysmemFirstStats sf{};
        nm_pm4_a8xx_get_a840_sysmem_first(&sf);
        const VscScan s(ib1, ib2);
        const bool want_gmem = k.gen8 ? (on ? k.want_gmem_on : k.want_first_off ? false : k.want_gmem_on && false)
                                     : k.want_gmem_on;
        const bool want_bin = k.gen8 ? (on ? k.want_bin_on : false) : k.want_bin_on;
        const bool want_first = on ? k.want_first_on : k.want_first_off;
        CHECK(ps.gmem_emitted == (want_gmem ? 1u : 0u) && ps.sysmem_emitted == (want_gmem ? 0u : 1u) &&
                  sf.passes == (want_first ? 1u : 0u) && s.bin_start == (want_bin ? 1u : 0u) &&
                  s.bin_end == (want_bin ? 1u : 0u),
              "%s (%s): gmem=%llu sysmem=%llu first=%llu bin_start=%u, want %s%s", k.name, on ? "narrow-on" : "narrow-off",
              static_cast<unsigned long long>(ps.gmem_emitted), static_cast<unsigned long long>(ps.sysmem_emitted),
              static_cast<unsigned long long>(sf.passes), s.bin_start, want_gmem ? "GMEM" : "sysmem",
              want_bin ? " with binning" : "");
        std::printf("%-32s %s gmem=%llu sysmem=%llu first=%llu bin=%u draws_use=%u draws_other=%u\n", k.name,
                    on ? "narrow-on " : "narrow-off", static_cast<unsigned long long>(ps.gmem_emitted),
                    static_cast<unsigned long long>(ps.sysmem_emitted), static_cast<unsigned long long>(sf.passes),
                    s.bin_start, s.draw_use, s.draw_not_use);
    }
}

// UBWC-compositor VSC exception. An unscissored UBWC colour pass the GMEM stage
// will bin (a840_vsc_gmem_candidate: VSC on, BO present, IB2, tile/draw fit, pipe plan) keeps GMEM and
// bins instead of the compositor sysmem take when the exception is on (default); NM_A840_COMPOSITOR_VSC=0
// (on=false here) restores every compositor take. Non-candidates (no BO, small/few-draw) keep sysmem in
// both modes, counted in a840_comp; a linear candidate and the A740 keep GMEM+VSC in both modes.
void test_compositor_vsc(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA740 = 0x43050a01u;
    const uint32_t G = NM_RENDER_MODE_GMEM, L = NM_LOAD_ACTION_LOAD;
    struct CVCase {
        const char *name;
        uint32_t chip;
        bool gen8;
        Pass pass;
        bool vsc_bo;
        bool want_gmem_when_on; // exception-on expectation (off: UBWC cases keep sysmem, controls GMEM)
        bool want_bin_when_on;
        bool want_comp_when_off; // counted by the compositor rule with the exception off
    };
    const CVCase cases[] = {
        {"A840 UBWC 3392x2400 20dr BO", kA840, true, {G, 3392, 2400, 20, L, true}, true, true, true, true},
        {"A840 UBWC 3392x2400 20dr noBO", kA840, true, {G, 3392, 2400, 20, L, true}, false, false, false, true},
        {"A840 UBWC 256x256 1dr small", kA840, true, {G, 256, 256, 1, L, true}, true, false, false, true},
        {"A840 linear 3392x2400 20dr BO", kA840, true, {G, 3392, 2400, 20, L}, true, true, true, false},
        {"A740 linear 1024x768 20dr BO", kA740, false, {G, 1024, 768, 20, L}, true, true, true, false},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        nm_pm4_a740_reset_pass_emit_stats();
        const std::vector<uint8_t> batch = make_batch(k.pass, false);
        NmPm4EmitConfig cfg = live_cfg(k.chip);
        if (k.vsc_bo) {
            cfg.vsc_bo_va = kVscVa;
            cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
        }
        NmPm4SegmentedResult r{};
        const NmEmitStatus st = k.gen8
            ? nm_pm4_a8xx_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r)
            : nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r);
        CHECK(st == NM_EMIT_OK && r.words && r.word_count > 0u, "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        if (st != NM_EMIT_OK) continue;
        std::vector<uint32_t> ib1(r.words, r.words + r.word_count);
        std::vector<uint32_t> ib2;
        if (r.ib2_words && r.ib2_word_count > 0u) ib2.assign(r.ib2_words, r.ib2_words + r.ib2_word_count);
        if (k.gen8) nm_pm4_a8xx_result_free(&r); else nm_pm4_a740_result_free(&r);
        NmPm4PassEmitStats ps{};
        if (k.gen8) nm_pm4_a8xx_get_pass_emit_stats(&ps); else nm_pm4_a740_get_pass_emit_stats(&ps);
        const uint64_t comp = nm_pm4_a8xx_get_a840_compositor_sysmem();
        const VscScan s(ib1, ib2);
        const bool want_gmem = on ? k.want_gmem_when_on : (k.want_comp_when_off ? false : k.want_gmem_when_on);
        const bool want_bin = on ? k.want_bin_when_on : (k.want_comp_when_off ? false : k.want_bin_when_on);
        const bool want_comp = !on && k.want_comp_when_off;
        // With the exception on, a non-candidate UBWC pass is still a compositor take.
        const bool want_comp_any = want_comp || (on && !k.want_gmem_when_on && k.gen8 && k.pass.ubwc);
        CHECK(ps.gmem_emitted == (want_gmem ? 1u : 0u) && ps.sysmem_emitted == (want_gmem ? 0u : 1u) &&
                  comp == (want_comp_any ? 1u : 0u) && s.bin_start == (want_bin ? 1u : 0u) &&
                  s.bin_end == (want_bin ? 1u : 0u),
              "%s (%s): gmem=%llu sysmem=%llu comp=%llu bin_start=%u, want %s%s", k.name,
              on ? "compvsc-on" : "compvsc-off", static_cast<unsigned long long>(ps.gmem_emitted),
              static_cast<unsigned long long>(ps.sysmem_emitted), static_cast<unsigned long long>(comp), s.bin_start,
              want_gmem ? "GMEM" : "sysmem", want_bin ? " with binning" : "");
        std::printf("%-32s %s gmem=%llu sysmem=%llu comp=%llu bin=%u draws_use=%u draws_other=%u\n", k.name,
                    on ? "compvsc-on " : "compvsc-off", static_cast<unsigned long long>(ps.gmem_emitted),
                    static_cast<unsigned long long>(ps.sysmem_emitted), static_cast<unsigned long long>(comp),
                    s.bin_start, s.draw_use, s.draw_not_use);
    }
}

// A 256 x 256 pass into a linear BGRA8 target: BEGIN_PASS, BIND plain, [viewport + scissor],
// DRAW, BIND B, DRAW, DRAW, BIND plain, DRAW, END_PASS. B reads colour attachment 0 (framebuffer fetch: fs_flags
// bits 8-15 = the colour mask) when `fetch`, else B is the plain pipeline again.
enum class RepeatFetch { None, Clean, Explicit, Alias, SideEffects, Unknown, Overlap, Rebind };
std::vector<uint8_t> make_fbf_batch(uint32_t render_mode, bool fetch, bool scissor,
                                    const NmCommandRecord *barrier = nullptr, bool before_bind = false,
                                    RepeatFetch repeat = RepeatFetch::None) {
    constexpr uint32_t w = 256u, h = 256u;
    Pipe plain = blend_pipe();
    Pipe reader = blend_pipe();
    if (fetch) reader.pl.fs_flags |= (1u << 8);
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, kColorVa, static_cast<uint64_t>(w) * h * 4u, NM_FMT_BGRA8_UNORM, w, h, w * 4u),
        make_res(2, NM_RES_SHADER_BINARY, kVsVa, 4096),
        make_res(3, NM_RES_SHADER_BINARY, kFsVa, 4096),
    };
    std::vector<uint8_t> payload;
    auto push = [&](const void *v, size_t n) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + n);
        std::memcpy(payload.data() + off, v, n);
        return off;
    };
    NmRenderPassBeginPayload rp{};
    rp.render_mode = render_mode;
    rp.color_count = 1;
    rp.sample_count = 1;
    rp.render_width = w;
    rp.render_height = h;
    rp.colors[0].va = kColorVa;
    rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
    rp.colors[0].width = w;
    rp.colors[0].height = h;
    rp.colors[0].stride_bytes = w * 4u;
    rp.colors[0].array_pitch_bytes = static_cast<uint64_t>(w) * h * 4u;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].layout = NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    if (repeat != RepeatFetch::None) {
        rp.color_count = 2;
        rp.colors[1] = rp.colors[0];
        if (repeat != RepeatFetch::Alias) rp.colors[1].va = kColorVa + (1u << 20);
        ress.push_back(make_res(4, NM_RES_TEXTURE_2D, rp.colors[1].va, rp.colors[1].size_bytes,
                                NM_FMT_BGRA8_UNORM, w, h, w * 4u));
        reader.mrt.mrt_count = 2;
        reader.mrt.mrts[1] = reader.mrt.mrts[0];
        if (repeat != RepeatFetch::Overlap) reader.mrt.mrts[0].ps_output_regid = 0xfcu;
        if (repeat != RepeatFetch::Unknown) reader.pl.fs_flags |= NM_FS_READONLY_BINDINGS;
        if (repeat != RepeatFetch::SideEffects) reader.link.flags |= NM_LINK_FLAG_FS_NO_SIDE_EFFECTS;
    }
    const uint32_t rp_off = push(&rp, sizeof(rp));
    auto push_pipe = [&](const Pipe &p, uint32_t *bytes) -> uint32_t {
        const uint32_t off = push(&p.pl, sizeof(p.pl));
        push(&p.mrt, sizeof(p.mrt));
        push(&p.link, sizeof(p.link));
        push(&p.ext2, sizeof(p.ext2));
        *bytes = static_cast<uint32_t>(payload.size()) - off;
        return off;
    };
    uint32_t plain_bytes = 0u, reader_bytes = 0u;
    const uint32_t plain_off = push_pipe(plain, &plain_bytes);
    const uint32_t reader_off = push_pipe(reader, &reader_bytes);
    NmViewportScissorPayload vp{};
    vp.width = static_cast<float>(w);
    vp.height = static_cast<float>(h);
    vp.zfar = 1.0f;
    vp.scissor_w = w;
    vp.scissor_h = h;
    vp.viewport_count = 1;
    vp.guardband_horz = 511;
    vp.guardband_vert = 511;
    const uint32_t vp_off = push(&vp, sizeof(vp));

    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    auto base = [](uint16_t opcode) {
        NmCommandRecord c{};
        c.opcode = opcode;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        return c;
    };
    {
        NmCommandRecord c = base(NM_CMD_BEGIN_PASS);
        c.resource_start = 0;
        c.resource_count = 1;
        c.payload_offset = rp_off;
        c.payload_bytes = sizeof(rp);
        c.inline_args[0] = 1;
        c.inline_args[1] = 1;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{0, 0, 0, kColorVa, 2, 0});
        if (repeat != RepeatFetch::None) rels.push_back({0, 3, 0, rp.colors[1].va, 2, 0});
    }
    auto bind = [&](uint32_t off, uint32_t bytes) {
        NmCommandRecord c = base(NM_CMD_BIND_RENDER_PIPELINE);
        c.resource_start = 1;
        c.resource_count = 2;
        c.payload_offset = off;
        c.payload_bytes = bytes;
        const uint32_t ci = static_cast<uint32_t>(cmds.size());
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{ci, 1, 0, kVsVa, 4, 0});
        rels.push_back(NmRelocEntry{ci, 2, 0, kFsVa, 4, 0});
    };
    auto draw = [&]() {
        NmCommandRecord c = base(NM_CMD_DRAW_PRIMITIVES);
        c.inline_args[0] = NM_PRIM_TRIANGLE_STRIP;
        c.inline_args[1] = 0ULL | (4ULL << 32);
        c.inline_args[2] = 1ULL;
        cmds.push_back(c);
    };
    bind(plain_off, plain_bytes);
    if (scissor) {
        NmCommandRecord c = base(NM_CMD_SET_VIEWPORT_SCISSOR);
        c.payload_offset = vp_off;
        c.payload_bytes = sizeof(vp);
        cmds.push_back(c);
    }
    draw();
    if (barrier && before_bind) cmds.push_back(*barrier);
    bind(reader_off, reader_bytes);
    if (barrier && !before_bind) cmds.push_back(*barrier);
    draw();
    if (repeat != RepeatFetch::None) {
        if (repeat == RepeatFetch::Rebind) bind(reader_off, reader_bytes);
        else {
            auto c = base(NM_CMD_SET_VIEWPORT_SCISSOR);
            c.payload_offset = vp_off;
            c.payload_bytes = sizeof(vp);
            cmds.push_back(c);
        }
        auto b = *barrier;
        if (repeat == RepeatFetch::Explicit) b.inline_args[3] = 0;
        cmds.push_back(b);
    }
    draw();
    bind(plain_off, plain_bytes);
    draw();
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_END_PASS;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.pass_id = 1;
        c.inline_args[0] = 1;
        cmds.push_back(c);
    }
    return build_batch(cmds, ress, rels, payload);
}

// The drain, packet for packet (IbWriter::emit_a840_sysmem_fb_feedback_drain).
bool is_fbf_drain_at(const std::vector<Op> &ops, size_t i) {
    if (i + 7u > ops.size()) return false;
    const auto ev = [&](size_t k, uint32_t e) { return ops[k].opcode == CP_EVENT_WRITE7 && ops[k].event == e; };
    return ev(i, CCU_CLEAN_COLOR) && ev(i + 1u, CCU_CLEAN_DEPTH) && ev(i + 2u, CACHE_INVALIDATE7) &&
           ev(i + 3u, CCU_RESOLVE_CLEAN) && ops[i + 4u].opcode == CP_WAIT_MEM_WRITES &&
           ops[i + 5u].opcode == CP_WAIT_FOR_IDLE && ops[i + 6u].opcode == CP_WAIT_FOR_ME;
}

bool is_draw_op(uint32_t opcode) {
    return opcode == CP_DRAW_INDX_OFFSET || opcode == CP_DRAW_INDIRECT || opcode == CP_DRAW_INDX_INDIRECT ||
           opcode == CP_DRAW_INDIRECT_MULTI || opcode == CP_DRAW_AUTO;
}

// Decode the controls *at* individual draws: an LRZ clear on its own is not a win,
// and leaving either unit enabled for the fetch is a correctness bug.
void test_lrz_prefix(bool enabled) {
    TableDraw solid, fetch, kill, unknown, masked, reverse, readonly;
    fetch.pipe = TableDraw::ReadsPicture;
    kill.pipe = TableDraw::Discard;
    unknown.pipe = TableDraw::Blend; // no FS_NO_SIDE_EFFECTS proof
    masked.pipe = TableDraw::NoSample;
    reverse.cmp = NM_COMPARE_GREATER;
    readonly.zwrite = false;
    constexpr uint32_t a829 = NM_ADRENO829_CHIP_ID;
    const TablePass sys{true};
    auto check = [&](const char *name, const std::vector<TableDraw> &draws, unsigned prefix,
                     TablePass pass, float clear = 1.0f, uint32_t chip = a829, uint32_t bytes = 4u << 20) {
        const auto batch = make_table_batch(draws, clear, pass);
        std::vector<uint32_t> plain, words;
        CHECK(emit(chip, true, batch, &plain) == NM_EMIT_OK, "%s: reference emit", name);
        LrzScratch lrz(bytes);
        auto &slot = lrz.tracker.slots[0];
        slot.depth_va = kDepthVa;
        slot.valid = 1;
        nm_pm4_a8xx_reset_pass_emit_stats();
        CHECK(emit(chip, true, batch, &words, &lrz) == NM_EMIT_OK, "%s: %s", name, nm_pm4_a8xx_last_error_detail());
        const unsigned want = enabled ? prefix : 0;
        CHECK(!slot.valid, "%s: stale cross-pass slot", name);
        CHECK(nm_pm4_a8xx_get_a840_lrz_passes() == (want != 0), "%s: wrong LRZ counter", name);
        if (!want) {
            CHECK(words == plain, "%s: fallback stream differs", name);
            return;
        }
        const LrzStream stream(words);
        CHECK(stream.clears == 1 && stream.flushes == 1, "%s: expected one clear and flush", name);
        uint32_t ctrl = 0, ctrl2 = 0, rb = 0;
        size_t draw = 0;
        for (size_t i = 0; i < words.size();) {
            const uint32_t w = words[i];
            if ((w >> 28) == 4u) {
                const uint32_t n = w & 0x7fu, reg = (w >> 8) & 0x3ffffu;
                for (uint32_t j = 0; j < n; ++j) {
                    if (reg + j == kRegLrzCntl) ctrl = words[i + 1 + j];
                    if (reg + j == kRegLrzCntl2) ctrl2 = words[i + 1 + j];
                    if (reg + j == REG_A6XX_RB_LRZ_CNTL) rb = words[i + 1 + j];
                }
                i += 1 + n;
            } else if ((w >> 28) == 7u) {
                const uint32_t op = (w >> 16) & 0x7fu;
                if (draw >= want) CHECK(!(ctrl | ctrl2 | rb), "%s: LRZ active past draw %u", name, want);
                if (is_draw_op(op)) {
                    if (draw < want) {
                        CHECK((ctrl & A8XX_GRAS_LRZ_CNTL_ENABLE) && ctrl2 && rb &&
                              bool(ctrl & A8XX_GRAS_LRZ_CNTL_LRZ_WRITE) == draws[draw].zwrite &&
                              bool(ctrl & A8XX_GRAS_LRZ_CNTL_GREATER) == (clear == 0),
                              "%s: invalid controls on draw %zu", name, draw);
                    }
                    ++draw;
                }
                i += 1 + (w & 0x7fffu);
            } else ++i;
        }
        CHECK(draw == draws.size(), "%s: lost a draw", name);
        std::printf("%s: LRZ on %u/%zu draws; one clear, one flush, slot discarded\n", name, want, draw);
    };
    // The OPD2515 MTLDepthStencilDescriptor reported stencil_enable even for a
    // D32-only pass. A real stencil attachment must still reject this prefix.
    TableDraw descriptor = solid;
    descriptor.sten = true;
    check("D32 descriptor stencil", {descriptor, descriptor, fetch}, 2, sys);
    check("D32S8 stencil", {descriptor, descriptor, fetch}, 0, {.sysmem = true, .combined_stencil = true});
    check("fetch", {solid, readonly, fetch, solid}, 2, sys);
    // Three commands per draw plus one viewport: 85 draws use exactly 16 KiB.
    std::vector<TableDraw> budget(84, solid);
    budget.push_back(fetch);
    check("mixed pass at scan budget", budget, 84, sys);
    budget.insert(budget.begin(), solid);
    check("long non-indexed", budget, 0, sys);
    budget.insert(budget.begin(), 300, solid);
    check("long indexed quads", budget, 0, {.sysmem = true, .index_count = 4});
    check("long indexed", budget, 385, {.sysmem = true, .index_count = 128});
    check("long indexed early barrier", budget, 0, {.sysmem = true, .barrier_before = 7, .index_count = 128});
    check("long indexed mid barrier", budget, 120, {.sysmem = true, .barrier_before = 120, .index_count = 128});
    check("reverse", {reverse, reverse, fetch}, 2, sys, 0);
    check("barrier", {solid, solid, solid}, 2, {true, 2});
    check("early barrier", {solid, solid, solid, fetch}, 0, {true, 1});
    check("direction change", {solid, solid, reverse, fetch}, 2, sys);
    check("no producer", {readonly, solid, fetch}, 0, sys);
    check("discard", {solid, kill, fetch}, 0, sys);
    check("unknown effects", {unknown, solid, fetch}, 0, sys);
    check("sample mask", {solid, masked, fetch}, 0, sys);
    check("raster feedback", {solid, solid, fetch}, 0, {true, UINT32_MAX, true});
    check("load", {solid, solid, fetch}, 0, {true, UINT32_MAX, false, true});
    check("short slot", {solid, solid, fetch}, 0, sys, 1, a829, 2u << 20);
    check("A840", {solid, solid, fetch}, 0, sys, 1, NM_ADRENO840_CHIP_ID);
}

void test_tail_cost() {
    TableDraw write, fetch;
    fetch.pipe = TableDraw::ReadsPicture;
    fetch.zwrite = false;
    auto cfg = live_cfg(NM_ADRENO829_CHIP_ID);
    cfg.vsc_bo_va = 0x126000000ULL;
    cfg.vsc_bo_bytes = 8u << 20;
    auto check = [&](const char *name, bool load, bool blend, bool tiny, bool mid_wait, bool tiled) {
        TablePass pass{.depth_load = load, .index_count = 128, .tiny_scissor = tiny,
                       .boundary_fences = true, .mid_wait = mid_wait, .tail_mrt = 3};
        write.pipe = blend ? TableDraw::Blend : TableDraw::Solid;
        const auto batch = make_table_batch({write, write, write, fetch}, 1.f, pass);
        const auto before = nm_pm4_a8xx_tail_stats(3);
        NmPm4SegmentedResult out{};
        const auto st = nm_pm4_a8xx_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &out);
        const auto after = nm_pm4_a8xx_tail_stats(3);
        CHECK(st == NM_EMIT_OK && after.valid - before.valid == !mid_wait && after.selected - before.selected == tiled &&
              after.binned - before.binned == tiled && after.sys_fetch - before.sys_fetch == !tiled,
              "%s: terminal bandwidth selection status=%d", name, int(st));
        nm_pm4_a8xx_result_free(&out);
    };
    check("depth prepass", true, false, false, false, true);
    check("cropped", true, false, true, false, false);
    check("opaque geometry", false, false, false, false, false);
    check("blended geometry", false, true, false, false, true);
    check("mid-pass wait", true, true, false, true, false);
}

// Follow IB2 calls instead of interpreting texture descriptors as packets.
// Check the controls at every draw, including the binning copy and each tile.
void test_lrz_tail(bool enabled, bool tiled) {
    const uint32_t chip = NM_ADRENO829_CHIP_ID;
    auto run = [&](const char *name, LrzScratch &lrz, const std::vector<TableDraw> &draws,
                   float clear, bool load, bool expect, bool explicit_barrier = false) {
        TablePass pass{.barrier_before = explicit_barrier ? 1u : UINT32_MAX, .depth_load = load,
                       .index_count = 128, .tail_mrt = load ? 3u : 6u};
        const auto batch = make_table_batch(draws, clear, pass);
        auto cfg = live_cfg(chip);
        cfg.vsc_bo_va = 0x126000000ULL;
        cfg.vsc_bo_bytes = 8u << 20;
        cfg.lrz_scratch_va = kLrzVa;
        cfg.lrz_scratch_bytes = lrz.bytes;
        cfg.lrz_tracker = &lrz.tracker;
        nm_pm4_a8xx_reset_pass_emit_stats();
        nm_pm4_a8xx_profile_arm(0x188000000ULL, 32);
        NmPm4SegmentedResult r{};
        const auto st = nm_pm4_a8xx_emit_batch_inprocess(batch.data(), batch.size(), kAsGen, &cfg, &r);
        CHECK(st == NM_EMIT_OK, "%s: emit %d: %s", name, int(st), nm_pm4_a8xx_last_error_detail());
        if (st != NM_EMIT_OK) return;
        NmPm4PassProfileEntry entries[8]{};
        uint32_t slots, start, end;
        const auto n = nm_pm4_a8xx_profile_take(entries, 8, &slots, &start, &end);
        const bool want = enabled && expect;
        CHECK(n && bool(entries[n-1].flags & (1u << 13)) == want, "%s: tail LRZ profile", name);
        CHECK(nm_pm4_a8xx_get_a829_tail_lrz_seeds() == (want && !load) &&
              nm_pm4_a8xx_get_a829_tail_lrz_reuses() == (want && load), "%s: seed/reuse counters", name);
        const auto &slot = lrz.tracker.slots[0];
        CHECK(!want || (slot.valid && slot.depth_va == kDepthVa && slot.prev_dir == (clear ? 1u : 2u)),
              "%s: depth image or direction lost", name);
        if (want || load) {
            const LrzStream stream({r.words, r.words + r.word_count});
            CHECK(stream.clears == (want && !load), "%s: unexpected LRZ clear", name);
            if (want) {
                CHECK(entries[n-1].kind == (tiled ? 1u : 2u) && bool(entries[n-1].flags & 1u) == tiled,
                      "%s: wrong render path", name);
                CHECK(stream.flushes == (tiled ? 2u : 1u) &&
                      stream.wrote(kRegLrzDepthClear, clear ? 0x3f800000u : 0u), "%s: LRZ flush or clear value", name);
            }
            unsigned draw = 0;
            uint32_t ctrl = 0, ctrl2 = 0, rb = 0;
            auto walk = [&](auto &self, const uint32_t *words, uint32_t count) -> void {
                for (uint32_t i = 0; i < count;) {
                    const auto w = words[i];
                    if ((w >> 28) == 4u) {
                        const uint32_t reg = (w >> 8) & 0x3ffffu, len = w & 0x7fu;
                        for (uint32_t j = 0; j < len; ++j) {
                            if (reg + j == kRegLrzCntl) ctrl = words[i+1+j];
                            if (reg + j == kRegLrzCntl2) ctrl2 = words[i+1+j];
                            if (reg + j == REG_A6XX_RB_LRZ_CNTL) rb = words[i+1+j];
                        }
                        i += 1 + len;
                    } else if ((w >> 28) == 7u) {
                        const uint32_t op = (w >> 16) & 0x7fu;
                        if (op == CP_INDIRECT_BUFFER) {
                            for (uint32_t j = 0; j < r.ib2_patch_count; ++j) {
                                const auto &p = r.ib2_patches[j];
                                if (p.ib1_word_offset == i+1) self(self, r.ib2_words + p.ib2_word_offset, p.ib2_word_count);
                            }
                        } else if (is_draw_op(op)) {
                            const auto &d = draws[draw % draws.size()];
                            const bool same = clear ? d.cmp == NM_COMPARE_LESS : d.cmp == NM_COMPARE_GREATER;
                            const bool active = want && same && d.pipe != TableDraw::ReadsPicture;
                            const bool write = active && !load && (!tiled || draw < draws.size());
                            CHECK(active ? (ctrl & A8XX_GRAS_LRZ_CNTL_ENABLE) && ctrl2 && rb &&
                                      bool(ctrl & A8XX_GRAS_LRZ_CNTL_GREATER) == !clear &&
                                      bool(ctrl & A8XX_GRAS_LRZ_CNTL_LRZ_WRITE) == write &&
                                      (!load || !(ctrl & A8XX_GRAS_LRZ_CNTL_DIR_WRITE)) : !(ctrl || ctrl2 || rb),
                                  "%s: draw %u ctrl=%x ctrl2=%x rb=%x", name, draw, ctrl, ctrl2, rb);
                            ++draw;
                        }
                        i += 1 + (w & 0x3fffu);
                    } else ++i;
                }
            };
            walk(walk, r.words, r.word_count);
            CHECK(draw && !(draw % draws.size()) && (!want || (draw > draws.size()) == tiled),
                  "%s: missing draws (%u)", name, draw);
        }
        nm_pm4_a8xx_result_free(&r);
    };
    for (float clear : {1.f, 0.f}) {
        TableDraw write, fetch;
        write.cmp = clear ? NM_COMPARE_LESS : NM_COMPARE_GREATER;
        fetch.pipe = TableDraw::ReadsPicture;
        fetch.zwrite = false;
        fetch.cmp = write.cmp; // matching compare: only suspension can disable LRZ here
        TableDraw blend = write;
        blend.pipe = TableDraw::Blend;
        blend.zwrite = false;
        TableDraw opposite = blend;
        opposite.cmp = clear ? NM_COMPARE_GREATER : NM_COMPARE_LESS;
        LrzScratch seed(4u << 20);
        run("six-target seed", seed, {write, write, write, fetch}, clear, false, true);
        auto retained = seed;
        run("mixed read-only load", retained, {blend, opposite, blend, fetch}, clear, true, true);
        run("second load", retained, {blend, blend, blend, fetch}, clear, true, true);
        auto reject = [&](const char *name, LrzScratch lrz, TableDraw bad, TableDraw final, bool barrier = false) {
            run(name, lrz, {blend, bad, blend, final}, clear, true, false, barrier);
        };
        reject("load writes depth", seed, write, fetch);
        auto bad = blend;
        bad.pipe = TableDraw::Discard;
        reject("discard", seed, bad, fetch);
        bad.pipe = TableDraw::NoColour;
        reject("unknown UAV access", seed, bad, fetch);
        reject("extra barrier", seed, blend, fetch, true);
        auto stale = seed;
        stale.tracker.slots[0].prev_dir = 0;
        reject("direction unknown", stale, blend, fetch);
        stale = seed;
        stale.tracker.slots[0].width++;
        reject("wrong width", stale, blend, fetch);
        stale = seed;
        stale.tracker.slot_bytes = 0x2000;
        reject("undersized slot", stale, blend, fetch);
        fetch.zwrite = true;
        reject("fetch writes depth", seed, blend, fetch);
        run("unsafe producer", seed, {write, write, write, fetch}, clear, false, false);
        CHECK(!seed.tracker.slots[0].valid, "unsafe producer kept its LRZ image");
    }
}

// Make the first reading draw match the gen8 draw bundle. The next one reads and writes
// the same colour again without another barrier: it must always get its own full drain.
void test_fbd_reuse(bool enabled) {
    constexpr uint16_t full = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
    struct Case {
        const char *name;
        uint32_t chip;
        uint16_t flags;
        bool tagged, before_bind, eligible;
    };
    for (const Case &k : {
        Case{"adjacent", NM_ADRENO829_CHIP_ID, full, true, false, true},
        Case{"rebind", NM_ADRENO829_CHIP_ID, full, true, true, false},
        Case{"flush only", NM_ADRENO829_CHIP_ID, NM_CMD_FLAG_REQUIRES_CACHE_FLUSH, true, false, false},
        Case{"invalidate only", NM_ADRENO829_CHIP_ID, NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE, true, false, false},
        Case{"Metal barrier", NM_ADRENO829_CHIP_ID, full, false, false, false},
        Case{"other chip", NM_ADRENO840_CHIP_ID, full, true, false, false},
    }) {
        NmCommandRecord barrier{};
        barrier.opcode = NM_CMD_BARRIER;
        barrier.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS | k.flags;
        barrier.pass_id = 1;
        barrier.inline_args[0] = k.tagged ? 1u : 0u;
        barrier.inline_args[2] = k.tagged ? 0u : 32u;
        const auto batch = make_fbf_batch(NM_RENDER_MODE_SYSMEM, true, false, &barrier, k.before_bind);
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const auto rc = emit(k.chip, true, batch, &words);
        CHECK(rc == NM_EMIT_OK, "%s: emit rc=%d [%s]", k.name, int(rc), nm_pm4_a8xx_last_error_detail());
        const auto ops = decode_pkt7(words);
        unsigned draw = 0, mask = 0;
        bool kept_barrier = false;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (is_draw_op(ops[i].opcode)) ++draw;
            if (is_fbf_drain_at(ops, i)) mask |= 1u << draw;
            if (draw == 1 && ops[i].opcode == CP_EVENT_WRITE7 && ops[i].event == CCU_CLEAN_COLOR &&
                i + 8 < ops.size() && ops[i + 1].event == CCU_CLEAN_DEPTH &&
                ops[i + 2].event == CCU_INVALIDATE_COLOR && ops[i + 3].event == CCU_INVALIDATE_DEPTH &&
                ops[i + 4].event == CACHE_INVALIDATE7 && ops[i + 5].event == CCU_RESOLVE_CLEAN &&
                ops[i + 6].opcode == CP_WAIT_MEM_WRITES && ops[i + 7].opcode == CP_WAIT_FOR_IDLE &&
                (enabled ? ops[i + 8].opcode == CP_WAIT_FOR_ME : is_fbf_drain_at(ops, i + 8))) {
                kept_barrier = true;
            }
        }
        NmPm4A840FbFetchDrainStats stats{};
        nm_pm4_a8xx_get_a840_fb_fetch_drain(&stats);
        const bool folded = enabled && k.eligible;
        CHECK(!k.eligible || kept_barrier, "%s: missing complete FB barrier or ME wait", k.name);
        CHECK(draw == 4u && mask == (folded ? 4u : 6u) && stats.fetch_draws == 2u &&
              stats.drained_draws == (folded ? 1u : 2u), "%s: draws=%u drain mask=%x drains=%llu fetches=%llu",
              k.name, draw, mask, (unsigned long long)stats.drained_draws, (unsigned long long)stats.fetch_draws);
        std::printf("%-16s dwords=%zu draws=%u drain mask=%x\n", k.name, words.size(), draw, mask);
    }
    // Two automatic fetches separated by viewport state. Count the actual
    // waits between draws, not the planner's number of barrier commands.
    for (auto r : {RepeatFetch::Clean, RepeatFetch::Explicit, RepeatFetch::Alias, RepeatFetch::SideEffects,
                   RepeatFetch::Unknown, RepeatFetch::Overlap, RepeatFetch::Rebind}) {
        NmCommandRecord b{};
        b.opcode = NM_CMD_BARRIER;
        b.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS | full;
        b.pass_id = 1;
        b.inline_args[0] = 1;
        b.inline_args[3] = NM_BARRIER_AUTO_FB_FETCH;
        const auto batch = make_fbf_batch(NM_RENDER_MODE_SYSMEM, true, false, &b, false, r);
        std::vector<uint32_t> words;
        CHECK(emit(NM_ADRENO829_CHIP_ID, true, batch, &words) == NM_EMIT_OK, "repeated fetch: emit failed");
        unsigned draws = 0, first = 0, second = 0;
        for (const auto &op : decode_pkt7(words)) {
            if (is_draw_op(op.opcode)) ++draws;
            if (op.opcode == CP_WAIT_FOR_IDLE) {
                if (draws == 1) ++first;
                if (draws == 2) ++second;
            }
        }
        CHECK(draws == 4 && first && (second == 0) == (enabled && r == RepeatFetch::Clean),
              "repeated fetch case %u: draws=%u first WFI=%u second WFI=%u", unsigned(r), draws, first, second);
        std::printf("repeated fetch %u: WFI %u + %u\n", unsigned(r), first, second);
    }
}

// want_mode: the drain mode this run's environment asks for (0 off, 1 reading draws, 2 every draw
// of a reading pass); spm: NATIVE_METAL_FB_FETCH_SPM=1 is set. For each case: which IB1 draws the drain precedes
// (a drain counts for the first draw after it; each drain must be followed by a draw before the next drain), the
// counters, and the A840 sysmem pass's GRAS_SC_CNTL single-prim mode.
void test_fb_fetch_drain(uint32_t want_mode, bool spm) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID;
    constexpr uint32_t kRegGrasScCntl = 0x8230u; // A8XX GRAS_SC_CNTL (a6xx.xml, variants A8XX-)
    struct {
        const char *name;
        uint32_t chip;
        uint32_t mode;
        bool fetch;
        bool scissor;
        bool want_sysmem;
        unsigned drained[3]; // drained draws in modes 0, 1, 2 (of 4)
    } const cases[] = {
        {"A840 sysmem fetch pass", kA840, NM_RENDER_MODE_SYSMEM, true, false, true, {0u, 2u, 4u}},
        {"A840 sysmem fetch scissored", kA840, NM_RENDER_MODE_SYSMEM, true, true, true, {0u, 2u, 4u}},
        {"A840 sysmem plain pass", kA840, NM_RENDER_MODE_SYSMEM, false, false, true, {0u, 0u, 0u}},
        {"A840 GMEM fetch pass", kA840, NM_RENDER_MODE_GMEM, true, true, false, {0u, 0u, 0u}},
        {"A830 sysmem fetch pass", kA830, NM_RENDER_MODE_SYSMEM, true, false, true, {0u, 0u, 0u}},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(k.chip, true, make_fbf_batch(k.mode, k.fetch, k.scissor), &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        CHECK(ps.sysmem_emitted == (k.want_sysmem ? 1u : 0u) && ps.gmem_emitted == (k.want_sysmem ? 0u : 1u),
              "%s: gmem=%llu sysmem=%llu, want %s", k.name, static_cast<unsigned long long>(ps.gmem_emitted),
              static_cast<unsigned long long>(ps.sysmem_emitted), k.want_sysmem ? "sysmem" : "GMEM");
        const std::vector<Op> ops = decode_pkt7(words);
        unsigned drains = 0u, draws = 0u, drained = 0u, orphan = 0u;
        bool pending = false;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (is_fbf_drain_at(ops, i)) {
                if (pending) ++orphan;
                pending = true;
                ++drains;
                i += 6u;
                continue;
            }
            if (is_draw_op(ops[i].opcode)) {
                ++draws;
                if (pending) ++drained;
                pending = false;
            }
        }
        if (pending) ++orphan;
        NmPm4A840FbFetchDrainStats fs{};
        nm_pm4_a8xx_get_a840_fb_fetch_drain(&fs);
        const unsigned want = k.drained[want_mode];
        const bool a840_sys = k.chip == kA840 && k.want_sysmem;
        const uint64_t want_fetch = (a840_sys && k.fetch) ? 2u : 0u;
        const uint64_t want_passes = (a840_sys && k.fetch) ? 1u : 0u;
        CHECK(fs.mode == want_mode && fs.spm_overlap == (spm ? 1u : 0u), "%s: mode=%u spm=%u, want mode=%u spm=%u",
              k.name, fs.mode, fs.spm_overlap, want_mode, spm ? 1u : 0u);
        CHECK(drained == want && drains == want && orphan == 0u && (!k.want_sysmem || draws == 4u) &&
                  fs.drained_draws == want && fs.fetch_draws == want_fetch && fs.passes == want_passes,
              "%s: IB1 draws=%u drains=%u drained draws=%u orphan drains=%u counted drained=%llu fetch=%llu "
              "passes=%llu; want %u drained, fetch=%llu passes=%llu",
              k.name, draws, drains, drained, orphan, static_cast<unsigned long long>(fs.drained_draws),
              static_cast<unsigned long long>(fs.fetch_draws), static_cast<unsigned long long>(fs.passes), want,
              static_cast<unsigned long long>(want_fetch), static_cast<unsigned long long>(want_passes));
        if (want_mode == 1u && want == 2u) {
            // Mode 1: the drains precede exactly the two draws of the reading pipeline (the 2nd and 3rd).
            unsigned n = 0u, mask = 0u;
            bool p = false;
            for (size_t i = 0; i < ops.size(); ++i) {
                if (is_fbf_drain_at(ops, i)) {
                    p = true;
                    i += 6u;
                    continue;
                }
                if (is_draw_op(ops[i].opcode)) {
                    if (p) mask |= 1u << n;
                    p = false;
                    ++n;
                }
            }
            CHECK(mask == 0x6u, "%s: drained draw mask=0x%x, want 0x6 (the reading pipeline's two draws)", k.name,
                  mask);
        }
        uint32_t spm_field = ~0u;
        if (k.chip == kA840 && k.want_sysmem) {
            for (const auto &r : reg_writes(words)) {
                if (r.first == kRegGrasScCntl) spm_field = (r.second & A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__MASK) >>
                                                           A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__SHIFT;
            }
            const uint32_t want_spm = !k.fetch ? static_cast<uint32_t>(NO_FLUSH)
                                      : spm   ? static_cast<uint32_t>(FLUSH_PER_OVERLAP)
                                              : static_cast<uint32_t>(FLUSH_PER_OVERLAP_AND_OVERWRITE);
            CHECK(spm_field == want_spm, "%s: GRAS_SC_CNTL single_prim_mode=%u, want %u", k.name, spm_field, want_spm);
        }
        std::printf("%-30s draws=%u drains=%u drained=%u fbd=%llu fetch_draws=%llu passes=%llu spm=%d\n", k.name, draws,
                    drains, drained, static_cast<unsigned long long>(fs.drained_draws),
                    static_cast<unsigned long long>(fs.fetch_draws), static_cast<unsigned long long>(fs.passes),
                    spm_field == ~0u ? -1 : static_cast<int>(spm_field));
    }
}

// The A840 sysmem-first rule beyond the pass-mode table: a large linear pass and a depth pass
// the planner asked for in GMEM go to sysmem (mode 1 and 2), a scissored one only in mode 2 (counted as scissor_gmem
// in mode 1), a framebuffer-fetch pass keeps GMEM in every mode, the A830 on the same instance keeps GMEM, a pass the
// planner asked for in sysmem is not counted. sf_mode: this run's mode (0, 1, 2).
void test_sysmem_first(uint32_t sf_mode) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID;
    constexpr uint32_t G = NM_RENDER_MODE_GMEM, Y = NM_RENDER_MODE_SYSMEM, L = NM_LOAD_ACTION_LOAD;
    struct {
        const char *name;
        uint32_t chip;
        int kind; // 0 make_batch, 1 make_fbf_batch with a reading pipeline
        Pass pass;
        bool scissored;
        bool want_first[3]; // taken by the rule in modes 0, 1, 2
        bool want_scis[3];  // counted as a scissored pass kept in GMEM in modes 0, 1, 2
        bool asked_sysmem;
    } const cases[] = {
        {"A840 linear 3392x2400 9 draws", kA840, 0, {G, 3392, 2400, 9, L}, false, {false, true, true},
         {false, false, false}, false},
        {"A840 linear 3392x2400 scissored", kA840, 0, {G, 3392, 2400, 9, L}, true, {false, false, true},
         {false, true, false}, false},
        {"A840 depth 1024x768 6 draws", kA840, 0, {G, 1024, 768, 6, NM_LOAD_ACTION_CLEAR, false, true}, false,
         {false, true, true}, {false, false, false}, false},
        {"A840 fetch pass unscissored", kA840, 1, {G, 0, 0, 0, L}, false, {false, false, false}, {false, false, false},
         false},
        {"A840 fetch pass scissored", kA840, 1, {G, 0, 0, 0, L}, true, {false, false, false}, {false, false, false},
         false},
        {"A840 sysmem asked 3392x2400", kA840, 0, {Y, 3392, 2400, 9, L}, false, {false, false, false},
         {false, false, false}, true},
        {"A830 linear 3392x2400 9 draws", kA830, 0, {G, 3392, 2400, 9, L}, false, {false, false, false},
         {false, false, false}, false},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const std::vector<uint8_t> batch =
            k.kind == 1 ? make_fbf_batch(k.pass.mode, true, k.scissored) : make_batch(k.pass, k.scissored);
        const NmEmitStatus st = emit(k.chip, true, batch, &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        NmPm4A840SysmemFirstStats sf{};
        nm_pm4_a8xx_get_a840_sysmem_first(&sf);
        const bool first = k.want_first[sf_mode];
        const bool scis = k.want_scis[sf_mode];
        const bool sysmem = first || k.asked_sysmem;
        CHECK(sf.mode == sf_mode && sf.passes == (first ? 1u : 0u) && sf.scissor_gmem == (scis ? 1u : 0u) &&
                  ps.sysmem_emitted == (sysmem ? 1u : 0u) && ps.gmem_emitted == (sysmem ? 0u : 1u),
              "%s: mode=%u passes=%llu scissor_gmem=%llu gmem=%llu sysmem=%llu; want mode %u, %s%s", k.name, sf.mode,
              static_cast<unsigned long long>(sf.passes), static_cast<unsigned long long>(sf.scissor_gmem),
              static_cast<unsigned long long>(ps.gmem_emitted), static_cast<unsigned long long>(ps.sysmem_emitted),
              sf_mode, sysmem ? "sysmem" : "GMEM", first ? " by the rule" : scis ? ", counted scissored" : "");
        std::printf("%-34s mode=%u first=%llu scis=%llu gmem=%llu sysmem=%llu words=%u\n", k.name, sf.mode,
                    static_cast<unsigned long long>(sf.passes), static_cast<unsigned long long>(sf.scissor_gmem),
                    static_cast<unsigned long long>(ps.gmem_emitted), static_cast<unsigned long long>(ps.sysmem_emitted),
                    static_cast<unsigned>(words.size()));
    }
}


// Mipmapped UBWC layout (Mesa fdl6 per-mip tables) + A840 descriptor
// decode. Modes: ubwc-mip-on (no switch in env), ubwc-mip-off (NM_A840_UBWC_MIP=0; the layout
// fn is read-once per process and reproduces the former mips>1 refusal exactly).
void test_ubwc_mip(bool enabled) {
    struct Case {
        uint32_t w, h;
        uint16_t fmt;
        uint32_t mips;
        uint32_t pitch0;
        uint32_t pixel_layer;
        uint32_t flag_layer;
        uint32_t lin_mask; // bit lvl set = linear fallback level
    };
    // Expected totals from the Mesa fdl6_layout_image model (fd6_layout.c), cross-checked
    // against Mesa's own fd6_layout_test.c a660 expectations (1024x1 RGBA8 case below).
    const Case cases[] = {
        {256, 256, NM_FMT_BGRA8_UNORM, 2, 1024, 327680, 8192, 0},
        {256, 256, NM_FMT_BGRA8_UNORM, 3, 1024, 344064, 12288, 0},
        {256, 256, NM_FMT_BGRA8_UNORM, 4, 1024, 352256, 16384, 0},
        {64, 64, NM_FMT_BGRA8_UNORM, 4, 256, 32768, 12288, 0x8},
        {32, 32, NM_FMT_BGRA8_UNORM, 3, 256, 16384, 8192, 0x4},
        {1024, 768, NM_FMT_BGRA8_UNORM, 3, 4096, 4128768, 28672, 0},
        {128, 128, NM_FMT_RG8_UNORM, 3, 256, 45056, 12288, 0},
        {512, 512, NM_FMT_RGBA16_FLOAT, 3, 4096, 2752512, 16384, 0},
        {1024, 1, NM_FMT_RGBA8_UNORM, 11, 4096, 139264, 28672, 0x780},
    };
    for (const Case &c : cases) {
        NmA8xxUbwcLayout L{};
        const NmEmitStatus st = nm_a8xx_compute_ubwc_layout(c.w, c.h, c.fmt, 1, c.mips, 1, &L);
        if (!enabled) {
            CHECK(st == NM_EMIT_ERR_UNSUPPORTED_FEATURE, "ubwc-mip-off: %ux%u mips=%u must refuse (st=%d)",
                  c.w, c.h, c.mips, (int)st);
            continue;
        }
        CHECK(st == NM_EMIT_OK, "ubwc-mip-on: %ux%u mips=%u layout (st=%d)", c.w, c.h, c.mips, (int)st);
        if (st != NM_EMIT_OK) continue;
        CHECK(L.mip_levels == c.mips && L.pixel_pitch == c.pitch0 &&
                  L.pixel_layer_size == c.pixel_layer && L.flag_layer_size == c.flag_layer &&
                  L.total_bo_bytes == (uint64_t)c.pixel_layer + c.flag_layer,
              "ubwc-mip-on: %ux%u mips=%u totals pitch=%u pixlayer=%u flaglayer=%u total=%llu", c.w, c.h,
              c.mips, L.pixel_pitch, L.pixel_layer_size, L.flag_layer_size,
              (unsigned long long)L.total_bo_bytes);
        uint32_t lin_mask = 0;
        for (uint32_t lvl = 0; lvl < c.mips; ++lvl) {
            if (L.level_linear[lvl]) lin_mask |= (1u << lvl);
            if (L.level_linear[lvl]) {
                CHECK(L.level_flag_pitch[lvl] == 0 && L.level_flag_size[lvl] == 0 &&
                          L.level_flag_pitch_reg_val[lvl] == 0,
                      "linear level %u of %ux%u must carry no flag slice", lvl, c.w, c.h);
            }
        }
        CHECK(lin_mask == c.lin_mask, "ubwc-mip-on: %ux%u mips=%u linear mask %x != %x", c.w, c.h, c.mips,
              lin_mask, c.lin_mask);
        // A840 descriptor route decode: MIPLVLS / ARRAY_PITCH / pitch / flag pitch+array pitch
        // in A8XX words must carry the fdl level-0 metrics of the mipmapped layout.
        NmA740TextureDescParams tp{};
        tp.gpu_va = 0x0000000110000000ULL;
        tp.width = c.w;
        tp.height = c.h;
        tp.depth_or_layers = 1;
        tp.stride_bytes = L.pixel_pitch;
        tp.mip_levels = c.mips;
        tp.sample_count = 1;
        tp.pixel_format = c.fmt;
        tp.layout = NM_LAYOUT_UBWC_4;
        tp.tex_type = NM_A740_TEX_2D;
        uint32_t a6[16]{};
        CHECK(nm_a740_pack_texture_descriptor(&tp, a6) == NM_EMIT_OK, "ubwc-mip-on: pack %ux%u mips=%u", c.w, c.h,
              c.mips);
        CHECK(((a6[0] >> 16) & 0xFu) == c.mips - 1, "descriptor MIPLVLS %ux%u mips=%u", c.w, c.h, c.mips);
        CHECK((a6[3] & 0x7FFFFFu) == (L.pixel_layer_size >> 12), "descriptor ARRAY_PITCH %ux%u mips=%u", c.w, c.h,
              c.mips);
        CHECK(((a6[2] & 0x1fffff80u) >> 7) == L.pixel_pitch, "descriptor PITCH %ux%u mips=%u", c.w, c.h, c.mips);
        CHECK((a6[9] & 0x1FFFFu) == (L.flag_layer_size >> 6), "descriptor FLAG array pitch %ux%u mips=%u", c.w, c.h,
              c.mips);
        CHECK((a6[10] & 0x7Fu) == (L.flag_pitch >> 6), "descriptor FLAG pitch %ux%u mips=%u", c.w, c.h, c.mips);
        uint32_t a8w[16]{};
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &tp, a8w) == NM_EMIT_OK,
              "A840 route pack %ux%u mips=%u", c.w, c.h, c.mips);
    }
    // The A2D scaled-blit chain over a UBWC mipmapped texture.
    // A840 (env on) emits one CP_BLIT per level pair addressing the fdl6 per-level pixel and
    // flag VAs; A740 and NM_A840_UBWC_MIP=0 reject honestly. Linear mipgen stream is covered
    // by the existing chain examples (byte-identical .rd in hosttest).
    {
        constexpr uint32_t kA840 = 0x44050a31u, kA740 = 0x43050a01u;
        constexpr uint64_t kTexVa = 0x0000000110000000ULL;
        struct MipCase { uint32_t w, h, mips; };
        for (const MipCase &mc : {MipCase{256, 256, 4}, MipCase{64, 64, 4}}) {
            NmA8xxUbwcLayout L{};
            const NmEmitStatus lst = nm_a8xx_compute_ubwc_layout(mc.w, mc.h, NM_FMT_BGRA8_UNORM, 1, mc.mips, 1, &L);
            if (!enabled) {
                CHECK(lst == NM_EMIT_ERR_UNSUPPORTED_FEATURE, "mipgen-off layout %ux%u", mc.w, mc.h);
            } else {
                CHECK(lst == NM_EMIT_OK, "mipgen-on layout %ux%u", mc.w, mc.h);
            }
            std::vector<NmResourceDescriptor> ress = {
                make_res(9, NM_RES_TEXTURE_2D, kTexVa, L.total_bo_bytes, NM_FMT_BGRA8_UNORM, mc.w, mc.h, L.pixel_pitch)};
            ress[0].layout = NM_LAYOUT_UBWC_4;
            ress[0].visibility.capability_flags |= NM_VIS_UBWC_APPROVED_BY_BACKEND;
            NmMipmapGenPayload mp{};
            mp.base_va = kTexVa;
            mp.total_size_bytes = L.total_bo_bytes;
            mp.width0 = mc.w;
            mp.height0 = mc.h;
            mp.pitch0 = L.pixel_pitch;
            mp.layer_size_bytes = L.pixel_layer_size;
            mp.pixel_format = NM_FMT_BGRA8_UNORM;
            mp.layout = NM_LAYOUT_UBWC_4;
            mp.mip_levels = (uint16_t)mc.mips;
            mp.array_layers = 1;
            mp.pitchalign_shift = L.pitchalign_rel + 6;
            std::vector<uint8_t> payload(sizeof(mp));
            std::memcpy(payload.data(), &mp, sizeof(mp));
            NmCommandRecord c{};
            c.opcode = NM_CMD_BLIT_GENERATE_MIPMAPS;
            c.resource_start = 0;
            c.resource_count = 1;
            c.payload_offset = 0;
            c.payload_bytes = (uint32_t)sizeof(mp);
            c.inline_args[0] = kTexVa;
            c.inline_args[1] = mc.mips;
            const std::vector<NmCommandRecord> cmds = {c};
            const std::vector<NmRelocEntry> rels = {NmRelocEntry{0, 0, 0, kTexVa, 3, 0}};
            const std::vector<uint8_t> batch = build_batch(cmds, ress, rels, payload);
            for (uint32_t chip : {kA840, kA740}) {
                const bool gen8 = chip == kA840;
                std::vector<uint32_t> words;
                const NmEmitStatus st = emit(chip, gen8, batch, &words);
                const bool want_ok = enabled && gen8;
                if (!want_ok) {
                    CHECK(st == NM_EMIT_ERR_UNSUPPORTED_FEATURE,
                          "mipgen %s %ux%u mips=%u: rc=%d want UNSUPPORTED", gen8 ? "A840" : "A740", mc.w, mc.h,
                          mc.mips, (int)st);
                    continue;
                }
                CHECK(st == NM_EMIT_OK && !words.empty(), "mipgen A840 %ux%u: emit rc=%d [%s]", mc.w, mc.h,
                      (int)st, nm_pm4_a8xx_last_error_detail());
                if (st != NM_EMIT_OK) continue;
                auto has_lo = [&](uint64_t va) {
                    const uint32_t lo = (uint32_t)(va & 0xFFFFFFFFu);
                    for (uint32_t w : words) if (w == lo) return true;
                    return false;
                };
                uint32_t blits = 0;
                for (size_t i = 0; i < words.size();) {
                    const uint32_t w = words[i];
                    if ((w >> 28) == 7u) {
                        if (((w >> 16) & 0x7Fu) == CP_BLIT) ++blits;
                        i += 1u + (w & 0x7FFFu);
                    } else if ((w >> 28) == 4u) {
                        i += 1u + (w & 0x7Fu);
                    } else {
                        ++i;
                    }
                }
                CHECK(blits == mc.mips - 1, "mipgen A840 %ux%u: %u CP_BLITs want %u", mc.w, mc.h, blits,
                      mc.mips - 1);
                for (uint32_t lvl = 0; lvl + 1u < mc.mips; ++lvl) {
                    const uint64_t src_pix = kTexVa + L.pixel_offset + L.level_pixel_offset[lvl];
                    const uint64_t dst_pix = kTexVa + L.pixel_offset + L.level_pixel_offset[lvl + 1u];
                    CHECK(has_lo(src_pix), "mipgen A840 %ux%u lvl%u src pixel VA in stream", mc.w, mc.h, lvl);
                    CHECK(has_lo(dst_pix), "mipgen A840 %ux%u lvl%u dst pixel VA in stream", mc.w, mc.h, lvl);
                    if (!L.level_linear[lvl]) {
                        CHECK(has_lo(kTexVa + L.level_flag_offset[lvl]),
                              "mipgen A840 %ux%u lvl%u src flag VA in stream", mc.w, mc.h, lvl);
                    }
                    if (!L.level_linear[lvl + 1u]) {
                        CHECK(has_lo(kTexVa + L.level_flag_offset[lvl + 1u]),
                              "mipgen A840 %ux%u lvl%u dst flag VA in stream", mc.w, mc.h, lvl);
                    }
                }
            }
        }
    }
    if (!enabled) {
        NmA8xxUbwcLayout L{};
        CHECK(nm_a8xx_compute_ubwc_layout(256, 256, NM_FMT_BGRA8_UNORM, 1, 1, 1, &L) == NM_EMIT_OK,
              "ubwc-mip-off: single-mip UBWC still computes");
        NmA740TextureDescParams tp{};
        tp.gpu_va = 0x0000000110000000ULL;
        tp.width = 256; tp.height = 256; tp.depth_or_layers = 1; tp.stride_bytes = 1024;
        tp.mip_levels = 4; tp.sample_count = 1; tp.pixel_format = NM_FMT_BGRA8_UNORM;
        tp.layout = NM_LAYOUT_UBWC_4; tp.tex_type = NM_A740_TEX_2D;
        uint32_t a6[16]{};
        CHECK(nm_a740_pack_texture_descriptor(&tp, a6) == NM_EMIT_ERR_UNSUPPORTED_FEATURE,
              "ubwc-mip-off: mipmapped UBWC descriptor refused exactly as before");
    }
}


// Mipmapped UBWC creation gate (NM_A840_UBWC_MIP, opt-in): a buffer-to-texture copy into level 0 of a mipmapped
// texture must write the pixels where the sampler descriptor of that texture reads them. The copy addresses the texture
// through a one-level layout (the level-0 flags, then the pixels), the descriptor through the whole chain (the flags of
// every level, then the pixels), so in the UBWC chain the two differ wherever the levels above 0 carry flags. The test
// takes the layout the front end's creation gate selects (descriptors_a8xx.h; mode b2t, the env value as the caller
// set it), emits the copy on the A840 instance and decodes RB_A2D_DEST_BUFFER_BASE, and packs the A840 descriptor.
void test_b2t_upload_vs_sampler() {
    constexpr uint32_t kA840 = 0x44050a31u;
    constexpr uint64_t kTex = 0x0000000110000000ULL, kBuf = 0x0000000120000000ULL;
    const int env_state = nm_a840_ubwc_mip_env_state(std::getenv("NM_A840_UBWC_MIP"));
    const bool ubwc = nm_chip_ubwc_mip_create_allowed(NM_ADRENO840_CHIP_ID, env_state) != 0;
    CHECK(!nm_chip_ubwc_mip_create_allowed(0x43050a01u, 1), "b2t: the gate must stay closed on the A740");
    CHECK(!nm_chip_ubwc_mip_create_allowed(NM_ADRENO840_CHIP_ID, -1) &&
              !nm_chip_ubwc_mip_create_allowed(NM_ADRENO840_CHIP_ID, 0) &&
              nm_chip_ubwc_mip_create_allowed(NM_ADRENO840_CHIP_ID, 1),
          "b2t: gate on the A840 must be open only for env state 1");
    CHECK(nm_a840_ubwc_mip_env_state(nullptr) == -1 && nm_a840_ubwc_mip_env_state("") == -1 &&
              nm_a840_ubwc_mip_env_state("0") == 0 && nm_a840_ubwc_mip_env_state("1") == 1,
          "b2t: env value parsing");
    struct Fmt { uint16_t fmt; uint32_t bpp; const char *n; };
    const Fmt fmts[] = {{NM_FMT_RGBA8_UNORM, 4, "RGBA8"},     {NM_FMT_RGBA8_UNORM_SRGB, 4, "RGBA8s"},
                        {NM_FMT_BGRA8_UNORM, 4, "BGRA8"},     {NM_FMT_RGB10A2_UNORM, 4, "RGB10A2"},
                        {NM_FMT_RG8_UNORM, 2, "RG8"},         {NM_FMT_R32_FLOAT, 4, "R32F"},
                        {NM_FMT_RGBA16_FLOAT, 8, "RGBA16F"}};
    struct Sz { uint32_t w, h; };
    const Sz sizes[] = {{16, 16},   {32, 32},     {64, 64},   {128, 128}, {256, 256}, {512, 512},
                        {1024, 1024}, {2048, 2048}, {1024, 768}, {640, 480}, {300, 200}};
    uint32_t cases = 0, same = 0, differ = 0;
    for (const Sz &sz : sizes) {
        uint32_t mips = 1;
        while ((std::max(sz.w, sz.h) >> mips) != 0u) ++mips;
        for (const Fmt &f : fmts) {
            ++cases;
            // Source rows 64-byte aligned, as the emitter requires of a 2D-engine copy (an app's tighter rows are
            // staged by the front end first); the texture side is what this test is about.
            const uint32_t bpr = (sz.w * f.bpp + 63u) & ~63u;
            uint64_t tex_bytes = 0;
            uint32_t pitch = 0;
            NmA8xxUbwcLayout U{};
            NmA740LinearMipLayout Lm{};
            NmEmitStatus lst;
            if (ubwc) {
                lst = nm_a8xx_compute_ubwc_layout(sz.w, sz.h, f.fmt, 1, mips, 1, &U);
                tex_bytes = U.total_bo_bytes;
                pitch = U.pixel_pitch;
            } else {
                lst = nm_a740_compute_linear_mip_layout(sz.w, sz.h, f.fmt, mips, 1, &Lm);
                tex_bytes = Lm.total_bo_bytes;
                pitch = Lm.level_pitch[0];
            }
            CHECK(lst == NM_EMIT_OK, "b2t %s %ux%u levels %u: layout rc=%d", f.n, sz.w, sz.h, mips, (int)lst);
            if (lst != NM_EMIT_OK) continue;
            const uint16_t layout = ubwc ? (uint16_t)NM_LAYOUT_UBWC_4 : (uint16_t)NM_LAYOUT_LINEAR;
            std::vector<NmResourceDescriptor> ress = {
                make_res(8, NM_RES_BUFFER, kBuf, (uint64_t)bpr * sz.h, NM_FMT_NONE, bpr * sz.h, 1, bpr * sz.h),
                make_res(9, NM_RES_TEXTURE_2D, kTex, tex_bytes, f.fmt, sz.w, sz.h, pitch)};
            ress[1].layout = layout;
            if (ubwc) ress[1].visibility.capability_flags |= NM_VIS_UBWC_APPROVED_BY_BACKEND;
            NmBufferTextureCopyPayload p{};  // the fields the planner fills for a level-0 upload
            p.buf_va = kBuf; p.tex_va = kTex; p.tex_size_bytes = tex_bytes; p.buf_bytes_per_row = bpr;
            p.tex_bytes_per_row = pitch; p.tex_width = sz.w; p.tex_height = sz.h;
            p.copy_width = sz.w; p.copy_height = sz.h; p.pixel_format = f.fmt; p.tex_layout = layout;
            std::vector<uint8_t> payload(sizeof p);
            std::memcpy(payload.data(), &p, sizeof p);
            NmCommandRecord r{};
            r.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE; r.resource_start = 0; r.resource_count = 2;
            r.payload_bytes = sizeof p; r.inline_args[0] = kBuf; r.inline_args[1] = kTex;
            const std::vector<NmRelocEntry> rel = {NmRelocEntry{0, 0, 0, kBuf, 1, 0}, NmRelocEntry{0, 1, 0, kTex, 2, 0}};
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(kA840, true, build_batch({r}, ress, rel, payload), &words);
            CHECK(st == NM_EMIT_OK, "b2t %s %ux%u levels %u: emit rc=%d [%s]", f.n, sz.w, sz.h, mips, (int)st,
                  nm_pm4_a8xx_last_error_detail());
            if (st != NM_EMIT_OK) continue;
            uint64_t dst = 0;
            bool seen_lo = false, seen_hi = false;
            for (auto &w : reg_writes(words)) {
                if (w.first == REG_A6XX_RB_A2D_DEST_BUFFER_BASE) { dst = (dst & ~0xFFFFFFFFULL) | w.second; seen_lo = true; }
                if (w.first == REG_A6XX_RB_A2D_DEST_BUFFER_BASE + 1) {
                    dst = (dst & 0xFFFFFFFFULL) | ((uint64_t)w.second << 32);
                    seen_hi = true;
                }
            }
            CHECK(seen_lo && seen_hi, "b2t %s %ux%u: no 2D engine destination in the stream", f.n, sz.w, sz.h);
            NmA740TextureDescParams tp{};
            tp.gpu_va = kTex; tp.width = sz.w; tp.height = sz.h; tp.depth_or_layers = 1; tp.stride_bytes = pitch;
            tp.mip_levels = mips; tp.sample_count = 1; tp.pixel_format = f.fmt; tp.layout = layout;
            tp.tex_type = NM_A740_TEX_2D;
            uint32_t d[16]{};
            const NmEmitStatus ds = nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &tp, d);
            CHECK(ds == NM_EMIT_OK, "b2t %s %ux%u levels %u: descriptor rc=%d", f.n, sz.w, sz.h, mips, (int)ds);
            if (ds != NM_EMIT_OK) continue;
            const uint64_t smp = ((uint64_t)(d[1] & 0x1FFFFu) << 32) | (d[0] & ~0x3Fu);
            const bool eq = dst == smp;
            eq ? ++same : ++differ;
            std::printf("b2t %-7s %4ux%-4u levels %2u %s: upload writes pixels at +%llu, sampler reads at +%llu%s\n",
                        f.n, sz.w, sz.h, mips, ubwc ? "UBWC  " : "linear", (unsigned long long)(dst - kTex),
                        (unsigned long long)(smp - kTex), eq ? "" : "  DIFFERENT");
        }
    }
    std::printf("b2t: NM_A840_UBWC_MIP=%s, gate %s (%s chain): %u cases, %u same address, %u differ\n",
                env_state < 0 ? "<unset>" : env_state ? "1" : "0", ubwc ? "open" : "closed", ubwc ? "UBWC" : "linear",
                cases, same, differ);
    CHECK(cases == 77u && same == 77u && differ == 0u, "b2t: %u of %u cases upload where the sampler does not read",
          differ, cases);
}

// Depth/stencil textures with mip levels (nm_a8xx_compute_ds_mip_layout). The layout numbers are what Mesa's
// fd6_layout.c gives for the Adreno 840. Every level of a D32F_S8 texture is a pass target, as the combined attachment
// and as the separate stencil of a D32F one: each depth, stencil, clear and tile load / store address in the stream must
// be the one of that level and plane, with the pitch of that level. A place that cannot hold the stencil plane is
// refused, and so are descriptors with levels for anything but a 1x one-layer 2D depth/stencil texture.
void test_ds_mips() {
    constexpr uint32_t kA840 = 0x44050a31u;
    struct Want { uint16_t fmt; uint32_t w, h, n, layer, off0[4], pit0[4], off1[4], pit1[4]; };
    const Want wants[] = {
        {NM_FMT_DEPTH32_FLOAT_STENCIL8, 16, 16, 4, 32768, {0, 4096, 8192, 12288}, {256, 256, 256, 256},
         {16384, 20480, 24576, 28672}, {128, 128, 128, 128}},
        {NM_FMT_DEPTH32_FLOAT_STENCIL8, 257, 257, 4, 643072, {0, 348160, 446464, 479232}, {1280, 768, 512, 256},
         {487424, 598016, 630784, 638976}, {384, 256, 128, 128}},
        {NM_FMT_DEPTH32_FLOAT, 257, 257, 4, 487424, {0, 348160, 446464, 479232}, {1280, 768, 512, 256}, {}, {}},
        {NM_FMT_DEPTH16_UNORM, 257, 257, 4, 299008, {0, 208896, 274432, 290816}, {768, 512, 256, 256}, {}, {}},
        {NM_FMT_STENCIL8, 257, 257, 4, 155648, {0, 110592, 143360, 151552}, {384, 256, 128, 128}, {}, {}},
    };
    for (const Want &w : wants) {
        NmA8xxDsMipLayout l{};
        CHECK(nm_a8xx_compute_ds_mip_layout(w.w, w.h, w.fmt, w.n, &l) == NM_EMIT_OK && l.mip_levels == w.n &&
                  l.layer_size == w.layer,
              "dsmips fmt %u %ux%u: layer %u, want %u", w.fmt, w.w, w.h, l.layer_size, w.layer);
        for (uint32_t i = 0; i < w.n; ++i) {
            CHECK(l.level_offset[0][i] == w.off0[i] && l.level_pitch[0][i] == w.pit0[i] &&
                      l.level_offset[1][i] == w.off1[i] && l.level_pitch[1][i] == w.pit1[i],
                  "dsmips fmt %u %ux%u level %u: %u/%u %u/%u", w.fmt, w.w, w.h, i, l.level_offset[0][i],
                  l.level_pitch[0][i], l.level_offset[1][i], l.level_pitch[1][i]);
        }
    }
    NmA8xxDsMipLayout l{};
    CHECK(nm_a8xx_compute_ds_mip_layout(16, 16, NM_FMT_DEPTH32_FLOAT, 6, &l) != NM_EMIT_OK &&
              nm_a8xx_compute_ds_mip_layout(16, 16, NM_FMT_DEPTH32_FLOAT, 0, &l) != NM_EMIT_OK &&
              nm_a8xx_compute_ds_mip_layout(16, 16, NM_FMT_DEPTH24_STENCIL8, 2, &l) != NM_EMIT_OK &&
              nm_a8xx_compute_ds_mip_layout(16, 16, NM_FMT_RGBA8_UNORM, 2, &l) != NM_EMIT_OK,
          "dsmips: a layout that must be refused was given");

    // One pass over a level. sep: the depth plane of the level is the depth attachment (a D32F view) and the level of the
    // D32F_S8 texture the separate stencil attachment. The attachment that carries the stencil place is `st`.
    auto emit_level = [&](NmRenderPassAttachmentDesc st, bool sep, uint32_t mode, uint32_t load, uint32_t samples,
                          std::vector<uint32_t> &words) {
        NmRenderPassBeginPayload rp{};
        rp.render_mode = mode;
        rp.has_depth_stencil = 1;
        rp.sample_count = samples;
        rp.render_width = st.width;
        rp.render_height = st.height;
        rp.stencil_clear_value = 0x5Au;
        rp.depth_stencil = st;
        if (sep) {
            rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
            rp.depth_stencil.clear_value[NM_ATT_DS_STENCIL_OFFSET_4K] = 0u;
            rp.depth_stencil.clear_value[NM_ATT_DS_STENCIL_PITCH] = 0u;
        }
        rp.depth_stencil.clear_value[0] = 0x3F800000u;
        rp.depth_stencil.load_action = static_cast<uint16_t>(load);
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS | (load << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                                 (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT) |
                                 (sep ? NM_ATT_FLAG_HAS_SEPARATE_STENCIL : 0u);
        st.clear_value[0] = 0x5Au;
        st.load_action = static_cast<uint16_t>(load);
        st.store_action = NM_STORE_ACTION_STORE;
        std::vector<uint8_t> payload(sizeof(rp) + (sep ? sizeof(st) : 0u));
        std::memcpy(payload.data(), &rp, sizeof(rp));
        if (sep) std::memcpy(payload.data() + sizeof(rp), &st, sizeof(st));
        std::vector<NmResourceDescriptor> ress = {
            make_res(4, NM_RES_TEXTURE_2D, st.va, st.size_bytes, NM_FMT_DEPTH32_FLOAT_STENCIL8, st.width, st.height,
                     st.stride_bytes)};
        ress[0].layout = NM_LAYOUT_TILED_6_3;
        NmCommandRecord b{};
        b.opcode = NM_CMD_BEGIN_PASS;
        b.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        b.pass_id = 1;
        b.resource_count = 1;
        b.payload_bytes = static_cast<uint32_t>(payload.size());
        b.inline_args[0] = 1;
        b.inline_args[1] = 1;
        NmCommandRecord e{};
        e.opcode = NM_CMD_END_PASS;
        e.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        e.pass_id = 1;
        e.inline_args[0] = 1;
        words.clear();
        return emit(kA840, true, build_batch({b, e}, ress, {NmRelocEntry{0, 0, 0, st.va, 2, 0}}, payload), &words);
    };
    const uint32_t pair_regs[] = {REG_A6XX_RB_DEPTH_BUFFER_BASE, REG_A6XX_RB_STENCIL_BUFFER_BASE,
                                  REG_A6XX_RB_A2D_DEST_BUFFER_BASE, REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE};
    uint32_t streams = 0, tile_streams = 0, refused = 0;
    struct Case { uint32_t w, h, n, level; };
    for (const Case &c : {Case{16, 16, 4, 0}, Case{16, 16, 4, 2}, Case{16, 16, 4, 3}, Case{257, 257, 4, 1},
                          Case{1696, 1000, 5, 0}, Case{1696, 1000, 5, 1}}) {
        CHECK(nm_a8xx_compute_ds_mip_layout(c.w, c.h, NM_FMT_DEPTH32_FLOAT_STENCIL8, c.n, &l) == NM_EMIT_OK, "layout");
        const uint64_t dva = kDepthVa + l.level_offset[0][c.level], sva = kDepthVa + l.level_offset[1][c.level];
        const uint32_t dpitch = l.level_pitch[0][c.level], spitch = l.level_pitch[1][c.level];
        NmRenderPassAttachmentDesc st{};
        st.va = dva;
        st.size_bytes = sva + l.level_size[1][c.level] - dva;
        st.width = std::max(1u, c.w >> c.level);
        st.height = std::max(1u, c.h >> c.level);
        st.stride_bytes = dpitch;
        st.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        st.layout = NM_LAYOUT_TILED_6_3;
        st.clear_value[NM_ATT_DS_STENCIL_OFFSET_4K] = static_cast<uint32_t>((sva - dva) >> 12);
        st.clear_value[NM_ATT_DS_STENCIL_PITCH] = spitch;
        for (bool sep : {false, true})
            for (uint32_t mode : {uint32_t(NM_RENDER_MODE_GMEM), uint32_t(NM_RENDER_MODE_SYSMEM)})
                for (uint32_t load : {uint32_t(NM_LOAD_ACTION_CLEAR), uint32_t(NM_LOAD_ACTION_LOAD)}) {
                    std::vector<uint32_t> words;
                    const NmEmitStatus es = emit_level(st, sep, mode, load, 1u, words);
                    CHECK(es == NM_EMIT_OK, "dsmips %ux%u level %u sep=%d mode %u load %u: rc=%d [%s]", c.w, c.h, c.level,
                          sep, mode, load, (int)es, nm_pm4_a8xx_last_error_detail());
                    if (es != NM_EMIT_OK) continue;
                    ++streams;
                    const auto regs = reg_writes(words);
                    bool depth_seen = false, stencil_seen = false, tiles = false;
                    for (size_t i = 0; i + 1u < regs.size(); ++i) {
                        const uint32_t reg = regs[i].first;
                        for (uint32_t pr : pair_regs) {
                            if (reg != pr || regs[i + 1u].first != pr + 1u) continue;
                            const uint64_t va = regs[i].second | (static_cast<uint64_t>(regs[i + 1u].second) << 32);
                            if (va == 0ULL) continue; // reset value of an unused buffer
                            const bool ok = pr == REG_A6XX_RB_DEPTH_BUFFER_BASE     ? va == dva
                                            : pr == REG_A6XX_RB_STENCIL_BUFFER_BASE ? va == sva
                                                                                    : (va == dva || va == sva);
                            CHECK(ok, "dsmips %ux%u level %u sep=%d mode %u load %u: reg 0x%04x = +0x%llx", c.w, c.h,
                                  c.level, sep, mode, load, pr, (unsigned long long)(va - kDepthVa));
                            depth_seen = depth_seen || pr == REG_A6XX_RB_DEPTH_BUFFER_BASE;
                            stencil_seen = stencil_seen || pr == REG_A6XX_RB_STENCIL_BUFFER_BASE;
                            tiles = tiles || pr == REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE;
                        }
                        if (reg == REG_A6XX_RB_DEPTH_BUFFER_PITCH && regs[i].second != 0u)
                            CHECK(regs[i].second == dpitch >> 6, "dsmips level %u: depth pitch %u", c.level, regs[i].second);
                        if (reg == REG_A6XX_RB_STENCIL_BUFFER_PITCH && regs[i].second != 0u)
                            CHECK(regs[i].second == spitch >> 6, "dsmips level %u: stencil pitch %u", c.level,
                                  regs[i].second);
                    }
                    CHECK(depth_seen && stencil_seen, "dsmips %ux%u level %u sep=%d mode %u load %u: no %s base", c.w, c.h,
                          c.level, sep, mode, load, depth_seen ? "stencil" : "depth");
                    tile_streams += tiles ? 1u : 0u;
                    // A place that does not hold the plane: only one of the two words, a pitch off its unit, past the end
                    // of the memory, inside the depth plane, and (combined) a multisampled pass.
                    for (int bad = 0; bad < (sep ? 5 : 6); ++bad) {
                        NmRenderPassAttachmentDesc x = st;
                        if (bad == 0) x.clear_value[NM_ATT_DS_STENCIL_OFFSET_4K] = 0u;
                        if (bad == 1) x.clear_value[NM_ATT_DS_STENCIL_PITCH] = 0u;
                        if (bad == 2) x.clear_value[NM_ATT_DS_STENCIL_PITCH] += 64u;
                        if (bad == 3) x.clear_value[NM_ATT_DS_STENCIL_OFFSET_4K] += 4096u;
                        if (bad == 4) x.size_bytes -= 4096u;
                        const NmEmitStatus bs = emit_level(x, sep, mode, load, bad == 5 ? 4u : 1u, words);
                        CHECK(bs != NM_EMIT_OK, "dsmips level %u sep=%d mode %u load %u: bad place %d accepted", c.level, sep,
                              mode, load, bad);
                        refused += bs != NM_EMIT_OK ? 1u : 0u;
                    }
                }
    }

    CHECK(nm_a8xx_compute_ds_mip_layout(16, 16, NM_FMT_DEPTH32_FLOAT_STENCIL8, 4, &l) == NM_EMIT_OK, "layout");
    NmA740TextureDescParams tp{};
    tp.gpu_va = kDepthVa;
    tp.width = tp.height = 16;
    tp.depth_or_layers = 1;
    tp.mip_levels = 4;
    tp.sample_count = 1;
    tp.stride_bytes = l.level_pitch[0][0];
    tp.array_pitch_bytes = l.layer_size;
    tp.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
    tp.layout = NM_LAYOUT_TILED_6_3;
    tp.tex_type = NM_A740_TEX_2D;
    uint32_t d[16]{}, one[16]{};
    CHECK(nm_chip_pack_texture_descriptor(kA840, &tp, d) == NM_EMIT_OK, "dsmips: descriptor of the chain refused");
    NmA740TextureDescParams t1 = tp;
    t1.mip_levels = 1;
    CHECK(nm_chip_pack_texture_descriptor(kA840, &t1, one) == NM_EMIT_OK, "dsmips: descriptor of one level refused");
    uint32_t words_changed = 0;
    for (int i = 0; i < 16; ++i) words_changed += d[i] != one[i] ? 1u : 0u;
    CHECK(words_changed == 1u, "dsmips: levels change %u descriptor words, want only the level count", words_changed);
    for (int bad = 0; bad < 4; ++bad) {
        NmA740TextureDescParams x = tp;
        if (bad == 0) x.pixel_format = NM_FMT_RGBA8_UNORM;
        if (bad == 1) { x.depth_or_layers = 2; x.tex_type = NM_A740_TEX_2D_ARRAY; }
        if (bad == 2) x.mip_levels = 6;
        if (bad == 3) { x.sample_count = 4; x.stride_bytes = 1024; x.tex_type = NM_A740_TEX_2D_MS; }
        CHECK(nm_chip_pack_texture_descriptor(kA840, &x, d) != NM_EMIT_OK, "dsmips: bad descriptor %d accepted", bad);
    }
    std::printf("dsmips: %u pass streams (%u with tile loads / stores), %u bad places refused\n", streams, tile_streams,
                refused);
}

// PR #71 ff59e20 pass profiler (gen8, opt-in). Modes: prof-on (caller
// arms the A8XX instance explicitly here; FFI env is the device path), prof-off (never armed:
// take() returns nothing and no CP_REG_TO_MEM timestamp writes appear). The A7XX instance is
// never armed by the FFI, so its stream contains no profiler writes in either mode.
void test_profiler(bool prof_on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA740 = 0x43050a01u;
    constexpr uint64_t kTsVa = 0x0000000112000000ULL;
    struct ProfCase {
        const char *name;
        Pass pass;
        uint32_t want_kind;
        bool scissored;
    };
    const ProfCase cases[] = {
        {"A840 sysmem small", {NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD}, 2u, false},
        // Scissored passes keep GMEM under the sysmem-first rules (ModeCase table).
        {"A840 GMEM big", {NM_RENDER_MODE_GMEM, 3392, 2400, 9, NM_LOAD_ACTION_LOAD}, 1u, true},
    };
    for (const ProfCase &k : cases) {
        const std::vector<uint8_t> batch = make_batch(k.pass, k.scissored);
        std::vector<uint32_t> words;
        if (prof_on) {
            nm_pm4_a8xx_profile_arm(kTsVa, 2048);
        }
        const NmEmitStatus st = emit(kA840, true, batch, &words);
        CHECK(st == NM_EMIT_OK, "profiler %s %s: emit rc=%d [%s]", prof_on ? "on" : "off", k.name,
              (int)st, nm_pm4_a8xx_last_error_detail());
        NmPm4PassProfileEntry entries[64]{};
        uint32_t total_slots = 0xFFFFFFFFu, b_start = 0xFFFFFFFFu, b_end = 0xFFFFFFFFu;
        const uint32_t n = nm_pm4_a8xx_profile_take(entries, 64, &total_slots, &b_start, &b_end);
        static_assert(sizeof(NmPm4A8xxPassDetail) == 128);
        const auto *detail = nm_pm4_a8xx_profile_details(n);
        CHECK((detail != nullptr) == (n > 0), "profile details must match exactly one captured batch");
        CHECK(!nm_pm4_a8xx_profile_details(n + 1), "profile details must reject stale counts");
        const char *mode = std::getenv("NATIVE_METAL_PROFILE_PASSES");
        const bool diagnose = mode && std::strcmp(mode, "diagnose") == 0;
        for (uint32_t i = 0; detail && i < n; ++i) {
            if (entries[i].kind == 2u && diagnose) {
                CHECK(detail[i].setup_slot > b_start && detail[i].setup_slot < entries[i].ts_start_slot,
                      "setup stamp must precede sysmem draws");
            } else {
                CHECK(detail[i].setup_slot == UINT32_MAX, "unexpected setup measurement");
            }
        }
        // CP_REG_TO_MEM timestamp writes to the armed BO, in slot order.
        std::vector<uint64_t> ts_dsts;
        for (size_t i = 0; i < words.size();) {
            const uint32_t w = words[i];
            if ((w >> 28) == 7u) {
                const uint32_t count = w & 0x7FFFu;
                const uint32_t opcode = (w >> 16) & 0x7Fu;
                if (opcode == CP_REG_TO_MEM && count == 3u && i + 3u < words.size()) {
                    ts_dsts.push_back(words[i + 2u] | (static_cast<uint64_t>(words[i + 3u]) << 32));
                }
                i += 1u + count;
            } else if ((w >> 28) == 4u) {
                i += 1u + (w & 0x7Fu);
            } else {
                ++i;
            }
        }
        if (!prof_on) {
            CHECK(n == 0 && total_slots == 0, "profiler off %s: take n=%u slots=%u", k.name, n, total_slots);
            CHECK(ts_dsts.empty(), "profiler off %s: %zu timestamp writes in stream", k.name, ts_dsts.size());
            continue;
        }
        CHECK(n >= 1, "profiler on %s: %u entries", k.name, n);
        CHECK(b_start == 0 && b_end == total_slots - 1 && total_slots >= 3,
              "profiler on %s: batch slots start=%u end=%u total=%u", k.name, b_start, b_end, total_slots);
        CHECK(ts_dsts.size() == total_slots, "profiler on %s: %zu stream timestamps vs %u slots", k.name,
              ts_dsts.size(), total_slots);
        for (size_t i = 0; i < ts_dsts.size(); ++i) {
            CHECK(ts_dsts[i] == kTsVa + 8ull * i, "profiler on %s: slot %zu dst=0x%llx", k.name, i,
                  (unsigned long long)ts_dsts[i]);
        }
        bool saw_kind = false;
        for (uint32_t i = 0; i < n; ++i) {
            if (entries[i].kind == k.want_kind) {
                saw_kind = true;
                CHECK(entries[i].ts_start_slot < entries[i].ts_end_slot,
                      "profiler on %s: kind%u slots %u..%u", k.name, entries[i].kind, entries[i].ts_start_slot,
                      entries[i].ts_end_slot);
                CHECK(entries[i].width == k.pass.w && entries[i].height == k.pass.h,
                      "profiler on %s: entry dims %ux%u", k.name, entries[i].width, entries[i].height);
            }
        }
        CHECK(saw_kind, "profiler on %s: no kind%u entry among %u", k.name, k.want_kind, n);
        // A740 instance is never armed: same batch emits with no timestamp writes, take is empty.
        std::vector<uint32_t> w740;
        const NmEmitStatus st7 = emit(kA740, false, batch, &w740);
        CHECK(st7 == NM_EMIT_OK, "profiler A740 %s: emit rc=%d", k.name, (int)st7);
        NmPm4PassProfileEntry e7[4]{};
        uint32_t s7 = 0xFFFFFFFFu;
        CHECK(nm_pm4_a740_profile_take(e7, 4, &s7, nullptr, nullptr) == 0 && s7 == 0,
              "profiler A740 %s: take must be empty", k.name);
    }
}

// GPUStartTime / GPUEndTime: an armed batch is the same stream with one packet more at each end (a whole pass in GMEM and in
// sysmem), and only the next batch is armed.
void test_batch_times() {
    constexpr uint32_t kA840 = 0x44050a31u;
    constexpr uint64_t kVa = 0x0000000112000010ULL;
    const Pass passes[] = {{NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD}, {NM_RENDER_MODE_GMEM, 3392, 2400, 9, NM_LOAD_ACTION_LOAD}};
    for (const Pass &pass : passes) {
        const std::vector<uint8_t> batch = make_batch(pass, pass.w > 256);
        std::vector<uint32_t> plain, timed, after;
        CHECK(emit(kA840, true, batch, &plain) == NM_EMIT_OK, "times: plain stream");
        nm_pm4_a8xx_batch_times_arm(kVa);
        CHECK(emit(kA840, true, batch, &timed) == NM_EMIT_OK, "times: armed stream");
        CHECK(emit(kA840, true, batch, &after) == NM_EMIT_OK, "times: the stream after it");
        CHECK(after == plain, "times: armed for more than one batch");
        // RB_DONE_TS, write enabled, from the always-on counter, to memory (adreno_pm4.xml, CP_EVENT_WRITE7).
        std::vector<uint64_t> places;
        std::vector<uint32_t> rest;
        uint32_t outside = 0u, inside = 0u;  // draws, and calls of a tile's draws
        for (size_t i = 0; i < timed.size();) {
            const uint32_t w = timed[i], count = (w >> 28) == 7u ? (w & 0x7FFFu) : (w >> 28) == 4u ? (w & 0x7Fu) : 0u;
            const uint32_t op = (w >> 28) == 7u ? ((w >> 16) & 0x7Fu) : 0u;
            if (op == CP_DRAW_INDX_OFFSET || op == CP_DRAW_AUTO || op == CP_INDIRECT_BUFFER) {
                ++(places.size() == 1u ? inside : outside);
            }
            if (op == CP_EVENT_WRITE7 && count == 3u && (timed[i + 1u] & 0xFFu) == RB_DONE_TS) {
                CHECK(((timed[i + 1u] >> 20) & 7u) == 3u && ((timed[i + 1u] >> 24) & 1u) == 0u && (timed[i + 1u] >> 27) == 1u,
                      "times: event word 0x%08x", timed[i + 1u]);
                places.push_back(timed[i + 2u] | static_cast<uint64_t>(timed[i + 3u]) << 32);

            } else {
                rest.insert(rest.end(), timed.begin() + i, timed.begin() + i + 1u + count);
            }
            i += 1u + count;
        }
        CHECK(places == (std::vector<uint64_t>{kVa, kVa + 8u}), "times: %zu places", places.size());
        CHECK(inside > 0u && outside == 0u, "times: %u draws between the two, %u outside", inside, outside);
        CHECK(rest == plain, "times: the rest of the stream differs (%zu words, %zu)", rest.size(), plain.size());
    }
}

} // namespace

// Profiler kinds 4/5 (UniXNU/NativeMetal PR #74 f4e09e78). Armed A840 emit of one small FILL_BUFFER:
// profext-on (NATIVE_METAL_PROFILE_PASSES_EXT=1 set by the caller) adds a BLIT entry (kind 4, c0_fmt = opcode)
// with its own timestamp pair; profext-off (no switch) has no kind-4 entry and only the batch timestamps.
void test_profiler_ext(bool ext_on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    constexpr uint64_t kTsVa = 0x0000000112000000ULL, kDstVa = 0x0000000113000000ULL;
    std::vector<NmResourceDescriptor> ress = {make_res(7, NM_RES_BUFFER, kDstVa, 4096)};
    NmCommandRecord fill{};
    fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
    fill.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    fill.resource_start = 0;
    fill.resource_count = 1;
    fill.inline_args[0] = kDstVa;
    fill.inline_args[1] = 256;
    fill.inline_args[2] = 0x5a5a5a5au;
    const std::vector<uint8_t> batch = build_batch({fill}, ress, {NmRelocEntry{0, 0, 0, kDstVa, 2, 0}}, {});
    nm_pm4_a8xx_profile_arm(kTsVa, 2048);
    std::vector<uint32_t> words;
    const NmEmitStatus st = emit(kA840, true, batch, &words);
    CHECK(st == NM_EMIT_OK, "profext %s: emit rc=%d [%s]", ext_on ? "on" : "off", (int)st,
          nm_pm4_a8xx_last_error_detail());
    NmPm4PassProfileEntry entries[16]{};
    uint32_t total = 0u, b_start = 0u, b_end = 0u;
    const uint32_t n = nm_pm4_a8xx_profile_take(entries, 16, &total, &b_start, &b_end);
    uint32_t blits = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        if (entries[i].kind != 4u) continue;
        ++blits;
        CHECK(entries[i].c0_fmt == NM_CMD_BLIT_FILL_BUFFER && entries[i].ts_start_slot < entries[i].ts_end_slot &&
                  entries[i].ts_end_slot < total,
              "profext on: blit entry opcode=%u slots %u..%u of %u", entries[i].c0_fmt, entries[i].ts_start_slot,
              entries[i].ts_end_slot, total);
    }
    if (ext_on) {
        CHECK(blits == 1u && total == 4u, "profext on: %u blit entries, %u slots (want 1, 4)", blits, total);
    } else {
        CHECK(blits == 0u && total == 2u, "profext off: %u blit entries, %u slots (want 0, 2)", blits, total);
    }
    std::printf("%-30s entries=%u blit=%u slots=%u\n", ext_on ? "A840 profext on fill" : "A840 profext off fill", n,
                blits, total);
}

// Short present-only IB (UniXNU/NativeMetal PR #74 f4e09e78, A840 only). A batch whose only command
// is NM_CMD_PRESENT_SCANOUT: on the A840 (no switch set) the IB1 keeps the CCU/LRZ/UCHE invalidations, the
// WFI and the final CP_THREAD_CONTROL BR, and drops the static init (no SP_UPDATE_CNTL, no
// CP_SET_DRAW_STATE / CP_SET_VISIBILITY_OVERRIDE). The A740 and, with NATIVE_METAL_DISABLE_PRESENT_SHORT=1
// (mode present-off), the A840 keep the full preamble. A present batch with a second command is never short.
void test_present_short(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u, kA829 = 0x44030a20u;
    NmCommandRecord pres{};
    pres.opcode = NM_CMD_PRESENT_SCANOUT;
    pres.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    NmCommandRecord bar{};
    bar.opcode = NM_CMD_BARRIER;
    bar.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
    const std::vector<uint8_t> only = build_batch({pres}, {}, {}, {});
    const std::vector<uint8_t> pair = build_batch({bar, pres}, {}, {}, {});
    struct Shape {
        size_t words = 0;
        int thread_br = 0, set_draw_state = 0, vis_override = 0, wfi = 0, ccu_inv = 0;
    };
    auto shape = [](const std::vector<uint32_t> &w) {
        Shape s{};
        s.words = w.size();
        for (const Op &op : decode_pkt7(w)) {
            if (op.opcode == CP_THREAD_CONTROL) ++s.thread_br;
            if (op.opcode == CP_SET_DRAW_STATE) ++s.set_draw_state;
            if (op.opcode == CP_SET_VISIBILITY_OVERRIDE) ++s.vis_override;
            if (op.opcode == CP_WAIT_FOR_IDLE) ++s.wfi;
            if (op.opcode == CP_EVENT_WRITE7 && (op.event == CCU_INVALIDATE_COLOR || op.event == CCU_INVALIDATE_DEPTH))
                ++s.ccu_inv;
        }
        return s;
    };
    for (uint32_t chip : {kA840, kA829}) {
        const bool gen8 = true;
        std::vector<uint32_t> w1, w2;
        const NmEmitStatus st1 = emit(chip, gen8, only, &w1);
        const NmEmitStatus st2 = emit(chip, gen8, pair, &w2);
        CHECK(st1 == NM_EMIT_OK && st2 == NM_EMIT_OK, "present %s: emit rc=%d/%d [%s]", chip == kA840 ? "A840" : "A829",
              static_cast<int>(st1), static_cast<int>(st2),
              gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        const Shape a = shape(w1), b = shape(w2);
        const bool want_short = on && gen8;
        // Both batches keep the invalidations, a WFI and the BOTH -> BR thread selection.
        CHECK(a.ccu_inv >= 2 && a.wfi >= 1 && a.thread_br >= 2, "present %s: ccu_inv=%d wfi=%d thread_ctl=%d",
              chip == kA840 ? "A840" : "A829", a.ccu_inv, a.wfi, a.thread_br);
        CHECK(b.set_draw_state >= 1 && b.vis_override >= 1, "present+barrier %s: full init expected (sds=%d vis=%d)",
              chip == kA840 ? "A840" : "A829", b.set_draw_state, b.vis_override);
        if (want_short) {
            CHECK(a.set_draw_state == 0 && a.vis_override == 0 && a.words + 100u < b.words,
                  "present A840: short IB1 expected (sds=%d vis=%d words=%zu vs %zu with a barrier)", a.set_draw_state,
                  a.vis_override, a.words, b.words);
        } else {
            CHECK(a.set_draw_state >= 1 && a.vis_override >= 1, "present %s: full init expected (sds=%d vis=%d)",
                  chip == kA840 ? "A840" : "A829", a.set_draw_state, a.vis_override);
        }
        std::printf("%-30s words=%zu (with barrier %zu) sds=%d vis=%d thread_ctl=%d\n",
                    gen8 ? "A840 present-only batch" : "A740 present-only batch", a.words, b.words, a.set_draw_state,
                    a.vis_override, a.thread_br);
    }
}

// Symmetric CCU clean-before-invalidate (UniXNU/NativeMetal PR #74 f4e09e78, A840 per-domain
// FastSync body). Cases: a 1-draw A840 sysmem colour pass (the draw leaves CCU dirty) whose internal
// barrier after the draw is COMPUTE->COLOR, COMPUTE->DEPTH_STENCIL or BLIT->DEPTH_STENCIL. The
// barrier's run is the events from the draw to the next CP_WAIT_FOR_IDLE; counted: CCU_INVALIDATE_x
// with no CCU_CLEAN_x before it in that run (an invalidate that drops dirty lines).
// ccuguard-on (no switch): 0 such invalidates. ccuguard-off (NATIVE_METAL_DISABLE_CCU_GUARD=1): the
// stream before W3, which has one.
struct CcuRuns {
    int unguarded_color = 0, unguarded_depth = 0, clean_color = 0, clean_depth = 0, inv_color = 0, inv_depth = 0;
};
static CcuRuns ccu_runs(const std::vector<Op> &ops, size_t from) {
    CcuRuns r{};
    bool cc = false, cd = false;
    for (size_t i = from; i < ops.size(); ++i) {
        const Op &op = ops[i];
        if (op.opcode == CP_WAIT_FOR_IDLE) {
            cc = cd = false;
            continue;
        }
        if (op.opcode != CP_EVENT_WRITE7) continue;
        if (op.event == CCU_CLEAN_COLOR) { cc = true; ++r.clean_color; }
        if (op.event == CCU_CLEAN_DEPTH) { cd = true; ++r.clean_depth; }
        if (op.event == CCU_INVALIDATE_COLOR) { ++r.inv_color; if (!cc) ++r.unguarded_color; }
        if (op.event == CCU_INVALIDATE_DEPTH) { ++r.inv_depth; if (!cd) ++r.unguarded_depth; }
    }
    return r;
}
void test_ccu_guard(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    const Pass p{NM_RENDER_MODE_SYSMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD};
    const struct {
        const char *name;
        uint32_t src, dst;
    } cases[] = {
        {"COMPUTE->COLOR", NM_STAGE_COMPUTE, NM_STAGE_COLOR_OUTPUT},
        {"COMPUTE->DEPTH", NM_STAGE_COMPUTE, NM_STAGE_DEPTH_STENCIL},
        {"BLIT->DEPTH", NM_STAGE_BLIT, NM_STAGE_DEPTH_STENCIL},
    };
    {
        for (const auto &k : cases) {
            // The barrier is the pass's internal barrier after its draw (texture/image hint 1).
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(kA840, true, make_batch(p, true, nullptr, true, k.src, k.dst, 1u), &words);
            CHECK(st == NM_EMIT_OK, "ccu guard %s: emit rc=%d [%s]", k.name, static_cast<int>(st),
                  nm_pm4_a8xx_last_error_detail());
            const std::vector<Op> ops = decode_pkt7(words);
            // The internal barrier's run: from the pass's draw to the next CP_WAIT_FOR_IDLE.
            size_t draw = ops.size();
            for (size_t i = 0; i < ops.size(); ++i) {
                if (ops[i].opcode == CP_DRAW_INDX_OFFSET) { draw = i; break; }
            }
            CHECK(draw < ops.size(), "ccu guard %s: no draw in the pass", k.name);
            std::vector<Op> run;
            for (size_t i = draw + 1u; i < ops.size() && ops[i].opcode != CP_WAIT_FOR_IDLE; ++i) run.push_back(ops[i]);
            const CcuRuns r = ccu_runs(run, 0u);
            std::printf("A840   %-16s ccu_guard=%d barrier run: clean c/d=%d/%d inv c/d=%d/%d unguarded c/d=%d/%d\n",
                        k.name, on ? 1 : 0, r.clean_color, r.clean_depth, r.inv_color, r.inv_depth, r.unguarded_color,
                        r.unguarded_depth);
            CHECK(r.inv_color + r.inv_depth >= 1, "ccu guard %s: the barrier must invalidate the CCU domain it feeds",
                  k.name);
            if (on) {
                // The draw left CCU colour (and, in the gen8 dirty model, depth) dirty: every invalidate in
                // the run follows a clean of its own partition.
                CHECK(r.unguarded_color == 0 && r.unguarded_depth == 0,
                      "ccu guard %s: invalidate with no clean before it (c=%d d=%d)", k.name, r.unguarded_color,
                      r.unguarded_depth);
            } else {
                // The stream before the invalidate runs with no clean before it.
                CHECK(r.unguarded_color + r.unguarded_depth >= 1,
                      "ccu guard %s: switch-off stream changed (expected the unguarded invalidate)", k.name);
            }
        }
    }
}

// Hardware generic clear of A840 sysmem passes (NATIVE_METAL_GENERIC_CLEAR=1, boot word nm-generic-clear=1;
// default 0). Per case: RB_RESOLVE_OPERATION writes of type BLIT_EVENT_CLEAR (2) = hardware clears, GRAS_A2D_DEST_BR
// writes (A8XX 0x8506, A7XX 0x8406) = A2D clears, and the nm_pm4_a8xx_get_generic_clear_stats deltas.
// genclear-off (no switch): no generic clear anywhere, counters 0 (the stream is W4's; the byte comparison against
// the comparison is done by the caller on the batches written to [batch-dir]). genclear-on (the caller sets
// NATIVE_METAL_GENERIC_CLEAR=1): eligible A840 aspects take the generic clear, the rest keep A2D, the A830 and the
// A740 are unchanged.
void test_generic_clear(bool on, const char *batch_dir) {
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID, kA740 = 0x43050a01u;
    constexpr uint32_t Y = NM_RENDER_MODE_SYSMEM, C = NM_LOAD_ACTION_CLEAR, L = NM_LOAD_ACTION_LOAD;
    NmPm4GenericClearStats s0{};
    nm_pm4_a8xx_get_generic_clear_stats(&s0);
    CHECK(s0.enabled == (on ? 1u : 0u), "generic clear enabled=%u, want %u", s0.enabled, on ? 1u : 0u);
    const char *override_clear = std::getenv("NATIVE_METAL_GENERIC_CLEAR");
    const bool automatic = !override_clear || !*override_clear;
    Pass large{Y, 3840, 2160, 1, C, true, true};
    large.color_fmt = NM_FMT_RGBA8_UNORM;
    Pass cropped = large;
    cropped.tw = 4096;
    Pass small = large;
    small.w = 1024;
    small.h = 768;
    struct {
        const char *tag;
        uint32_t chip;
        bool gen8;
        Pass pass;
        bool scissored;
        uint32_t want_hw_on, want_a2d_on, want_fb_on; // with the word on (A840 only; off: hw 0, fallback 0)
        uint32_t want_a2d_off;
        bool use_auto = false;
    } const cases[] = {
        {"a829_large", NM_ADRENO829_CHIP_ID, true, large, true, 2, 0, 0, 2, true},
        {"a829_cropped", NM_ADRENO829_CHIP_ID, true, cropped, true, 2, 0, 0, 2},
        {"a829_small", NM_ADRENO829_CHIP_ID, true, small, true, 2, 0, 0, 2},
        {"a840_large", kA840, true, large, true, 2, 0, 0, 2},
        {"a840_lin_256", kA840, true, {Y, 256, 256, 1, C}, true, 1, 0, 0, 1},
        {"a840_ubwc_256", kA840, true, {Y, 256, 256, 1, C, true}, true, 1, 0, 0, 1},
        {"a840_lin_d32f_256", kA840, true, {Y, 256, 256, 1, C, false, true}, true, 2, 0, 0, 2},
        {"a840_ubwc_ubwcd32f_256", kA840, true,
         {Y, 256, 256, 1, C, true, true, false, 0, 0, NM_FMT_DEPTH32_FLOAT, true}, true, 2, 0, 0, 2},
        {"a840_lin_d16_256", kA840, true,
         {Y, 256, 256, 1, C, false, true, false, 0, 0, NM_FMT_DEPTH16_UNORM}, true, 2, 0, 0, 2},
        // Depth24Stencil8 keeps its combined A2D clear (one A2D, two fallback aspects: depth and stencil); the
        // colour takes the generic clear.
        {"a840_lin_d24s8_256", kA840, true,
         {Y, 256, 256, 1, C, false, true, false, 0, 0, NM_FMT_DEPTH24_STENCIL8}, true, 1, 1, 2, 2},
        // Depth loaded: colour only.
        {"a840_lin_dload_256", kA840, true, {Y, 256, 256, 1, C, false, true, true}, true, 1, 0, 0, 1},
        // Render-area clears: linear has no block, 31x29 is fine; UBWC 31x29 is off the 16x4
        // BGRA8 block grid (A2D keeps it pixel exact); UBWC 32x16 is on it.
        {"a840_lin_31x29_of64", kA840, true, {Y, 31, 29, 1, C, false, false, false, 64, 64}, true, 1, 0, 0, 1},
        {"a840_ubwc_31x29_of64", kA840, true, {Y, 31, 29, 1, C, true, false, false, 64, 64}, true, 0, 1, 1, 1},
        {"a840_ubwc_32x16_of64", kA840, true, {Y, 32, 16, 1, C, true, false, false, 64, 64}, true, 1, 0, 0, 1},
        // The depth target of a 31x29 render area: TILED_6_3 at 16x4 granularity, off the grid.
        {"a840_lin_d32f_31x29_of64", kA840, true, {Y, 31, 29, 1, C, false, true, false, 64, 64}, true, 1, 1, 1, 2},
        // Load: no clear at all.
        {"a840_lin_load_256", kA840, true, {Y, 256, 256, 1, L}, true, 0, 0, 0, 0},
        {"a830_lin_256", kA830, true, {Y, 256, 256, 1, C}, true, 0, 1, 0, 1},
        {"a740_lin_256", kA740, false, {Y, 256, 256, 1, C}, true, 0, 1, 0, 1},
    };
    for (const auto &k : cases) {
        NmPm4GenericClearStats a{}, b{};
        nm_pm4_a8xx_get_generic_clear_stats(&a);
        const std::vector<uint8_t> batch = make_batch(k.pass, k.scissored);
        if (batch_dir) {
            const std::string path = std::string(batch_dir) + "/genclear_" + k.tag + ".batch";
            std::FILE *f = std::fopen(path.c_str(), "wb");
            CHECK(f && std::fwrite(batch.data(), 1, batch.size(), f) == batch.size(), "write %s", path.c_str());
            if (f) std::fclose(f);
        }
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(k.chip, k.gen8, batch, &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.tag, static_cast<int>(st),
              k.gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
        nm_pm4_a8xx_get_generic_clear_stats(&b);
        const uint32_t reg_dest_br = k.gen8 ? 0x8506u : 0x8406u;
        uint32_t hw = 0, a2d = 0;
        for (const auto &r : reg_writes(words)) {
            if (r.first == REG_A6XX_RB_RESOLVE_OPERATION &&
                ((r.second & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK) >> A6XX_RB_RESOLVE_OPERATION_TYPE__SHIFT) ==
                    BLIT_EVENT_CLEAR) {
                ++hw;
            }
            if (r.first == reg_dest_br) ++a2d;
        }
        const std::vector<Op> ops = decode_pkt7(words);
        uint32_t end_group = 0;
        for (const auto &op : ops) {
            if (op.opcode == CP_EVENT_WRITE7 && op.event == CCU_END_RESOLVE_GROUP) ++end_group;
        }
        const uint64_t dhw = b.hw_clears - a.hw_clears, dfb = b.fallback_clears - a.fallback_clears;
        const bool use = on || (automatic && k.use_auto);
        const uint32_t want_hw = use ? k.want_hw_on : 0u;
        const uint32_t want_a2d = use ? k.want_a2d_on : k.want_a2d_off;
        const uint32_t want_fb = on ? k.want_fb_on : 0u;
        CHECK(hw == want_hw && a2d == want_a2d && dhw == want_hw && dfb == want_fb,
              "%s: generic=%u a2d=%u counters hw+%llu fallback+%llu; want generic=%u a2d=%u hw+%u fallback+%u", k.tag,
              hw, a2d, static_cast<unsigned long long>(dhw), static_cast<unsigned long long>(dfb), want_hw, want_a2d,
              want_hw, want_fb);
        if (hw > 0u) {
            CHECK(end_group >= 1u, "%s: generic clear without CCU_END_RESOLVE_GROUP", k.tag);
        }
        std::printf("%-28s generic_clear=%u: hw clears=%u A2D clears=%u end_group=%u words=%zu (counter hw+%llu "
                    "fallback+%llu)\n",
                    k.tag, on ? 1u : 0u, hw, a2d, end_group, words.size(), static_cast<unsigned long long>(dhw),
                    static_cast<unsigned long long>(dfb));
    }
}

// binning-pass pipeline state (NATIVE_METAL_BINVS_STRIP=1, boot word nm-binvs-strip=1; default off).
//
// The reference is Turnip at Mesa 1b7dfc3d for this VS on A8XX: TU_DRAW_STATE_VS_BINNING = tu6_emit_variant(VS) +
// tu6_emit_vpc(VS, no HS/DS/GS/FS). That is, by register (A8XX offsets from a6xx.xml at the pin, written out so the
// check does not use the packers):
//   tu6_emit_xs VS      SP_VS_CNTL_0 a800, SP_VS_INSTR_SIZE a824, SP_VS_PROGRAM_COUNTER_OFFSET a81b, SP_VS_BASE
//                       a81c/a81d, SP_VS_PVT_MEM_PARAM a81e, _BASE a81f/a820, _SIZE a821, _STACK_OFFSET a825,
//                       SP_VS_VGS_CNTL a82d
//   tu6_emit_vs         PC_STEREO_RENDERING_CNTL 9b09, VFD_STEREO_RENDERING_CNTL a008, VPC_STEREO_RENDERING_CNTL
//                       931a, VFD_CNTL_1 a001
//   tu6_emit_vpc        SP_VS_OUTPUT_REG a803.., SP_VS_VPC_DEST_REG a813.., VPC_VS_CNTL 9300, VPC_VS_CLIP_CULL_CNTL
//                       9307, GRAS_CL_VS_CLIP_CULL_DISTANCE 8201, PC_VS_CNTL 9b02, SP_VS_OUTPUT_CNTL a802,
//                       VPC_VS_SIV_CNTL 930a, GRAS_SU_VS_SIV_CNTL 820e (no _V2 copies: CHIP <= A7XX only)
// plus four registers our full immutable state already carries for every pass and that Turnip also has in BINNING
// (rasterizer / streamout state, not FS state): VFD_CNTL_2..6 a002..a006, VPC_RAST_STREAM_CNTL 930d,
// VPC_SO_OVERRIDE 9305, GRAS_SU_POINT_MINMAX 820a, GRAS_SU_POINT_SIZE 820b. Each value must equal the full SDS's
// value for the same register (same pipeline, same formulas). Nothing FS-side may appear: SP_PS_* a980..a99f,
// SP_REG_PROG_ID a9c8..a9cb, RB_* 8800..88ff, VPC varying modes 9200..9215, the _V2 copies 9311 / 9314 / 9317.
// The program config (SP_xS_CONST_CONFIG / SP_xS_CONFIG, FS included) is the inline part and stays the full one, as
// Turnip keeps it in BINNING; the batch case checks the inline part drops only SP_PS_INITIAL_TEX_LOAD_CNTL.
struct BinvsBatchOut {
    NmEmitStatus st = NM_EMIT_ERR_INVALID_ARGUMENT;
    std::vector<uint32_t> ib1, ib2;
};

constexpr uint64_t kSdsVa = 0x0000000127000000ULL;

// The test_vsc A840 case (scissored 3392x2400 GMEM pass, 20 draws, HW VSC on) with the pipeline bound from an SDS
// segment at kSdsVa (`sds_dw` dwords, 0 = inline) and `bin_dw` binning-pass dwords packed after it.
BinvsBatchOut binvs_batch(uint32_t sds_dw, uint32_t bin_dw) {
    constexpr uint32_t kA840 = 0x44050a31u;
    const Pass k{NM_RENDER_MODE_GMEM, 3392, 2400, 20, NM_LOAD_ACTION_LOAD};
    std::vector<uint8_t> b = make_batch(k, true);
    // Patch the bind in place: add the SDS buffer as a resource is not needed by the emitter (it takes the VA as an
    // inline argument; the plan adds the reference), so only the inline arguments change.
    auto *hdr = reinterpret_cast<NmCommandBatchHeader *>(b.data());
    auto *cmds = reinterpret_cast<NmCommandRecord *>(b.data() + hdr->commands_offset);
    for (uint32_t i = 0; i < hdr->command_count; ++i) {
        if (cmds[i].opcode != NM_CMD_BIND_RENDER_PIPELINE) continue;
        cmds[i].inline_args[2] = sds_dw ? kSdsVa : 0ULL;
        cmds[i].inline_args[3] = sds_dw;
        cmds[i].inline_args[4] = bin_dw;
    }
    hdr->checksum = 0;
    const uint32_t crc = nm_command_batch_compute_checksum(b.data(), b.size());
    std::memcpy(b.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    NmPm4EmitConfig cfg = live_cfg(kA840);
    cfg.vsc_bo_va = kVscVa;
    cfg.vsc_bo_bytes = 8u * 1024u * 1024u;
    NmPm4SegmentedResult r{};
    BinvsBatchOut out;
    out.st = nm_pm4_a8xx_emit_batch_inprocess(b.data(), b.size(), kAsGen, &cfg, &r);
    if (out.st == NM_EMIT_OK) {
        if (r.words) out.ib1.assign(r.words, r.words + r.word_count);
        if (r.ib2_words && r.ib2_word_count > 0u) out.ib2.assign(r.ib2_words, r.ib2_words + r.ib2_word_count);
    }
    nm_pm4_a8xx_result_free(&r);
    return out;
}

// CP_SET_DRAW_STATE packets naming `va`, and type-4 / CP_CONTEXT_REG_BUNCH writes of `reg`, in IB1 + IB2.
unsigned count_draw_state(const BinvsBatchOut &o, uint64_t va) {
    unsigned n = 0;
    for (const auto *words : {&o.ib1, &o.ib2}) {
        for (size_t i = 0; i < words->size();) {
            const uint32_t w = (*words)[i];
            if ((w >> 28) == 7u) {
                const uint32_t count = w & 0x7FFFu;
                if (((w >> 16) & 0x7Fu) == CP_SET_DRAW_STATE) {
                    for (uint32_t j = 0; j + 2u < count + 0u && i + 3u + j < words->size() + 0u; j += 3u) {
                        const uint64_t a = (*words)[i + 2u + j] | (static_cast<uint64_t>((*words)[i + 3u + j]) << 32);
                        if (a == va) ++n;
                    }
                }
                i += 1u + count;
            } else if ((w >> 28) == 4u) {
                i += 1u + (w & 0x7Fu);
            } else {
                i += 1u;
            }
        }
    }
    return n;
}

unsigned count_reg(const BinvsBatchOut &o, uint32_t reg) {
    unsigned n = 0;
    for (const auto *words : {&o.ib1, &o.ib2}) {
        for (const auto &r : reg_writes(*words)) n += (r.first == reg) ? 1u : 0u;
    }
    return n;
}

void test_binvs(bool on) {
    // 1. The precompiled segments.
    Pipe p = blend_pipe();
    uint32_t full[1024]{}, bin[1024]{};
    uint32_t full_n = 0, bin_n = 0;
    const NmEmitStatus fst =
        nm_pm4_a8xx_compile_pso_draw_state(&p.pl, &p.mrt, &p.link, &p.ext2, full, 1024u, &full_n);
    CHECK(fst == NM_EMIT_OK && full_n > 0u, "full SDS rc=%d n=%u", static_cast<int>(fst), full_n);
    NmPm4BinvsStats s0{};
    nm_pm4_a8xx_get_binvs_stats(&s0);
    const NmEmitStatus bst =
        nm_pm4_a8xx_compile_pso_draw_state_binning(&p.pl, &p.mrt, &p.link, &p.ext2, bin, 1024u, &bin_n);
    NmPm4BinvsStats s1{};
    nm_pm4_a8xx_get_binvs_stats(&s1);
    CHECK(s1.enabled == (on ? 1u : 0u), "binvs stats enabled=%u want %u", s1.enabled, on ? 1u : 0u);
    if (!on) {
        CHECK(bst == NM_EMIT_ERR_UNSUPPORTED_FEATURE && bin_n == 0u && s1.compiled == s0.compiled,
              "word off: binning segment refused (rc=%d n=%u)", static_cast<int>(bst), bin_n);
    } else {
        CHECK(bst == NM_EMIT_OK && bin_n > 0u && bin_n < full_n && s1.compiled == s0.compiled + 1u,
              "word on: binning segment rc=%d n=%u (full %u)", static_cast<int>(bst), bin_n, full_n);
        const std::vector<uint32_t> fw(full, full + full_n), bw(bin, bin + bin_n);
        const auto fregs = reg_writes(fw), bregs = reg_writes(bw);
        std::vector<uint32_t> want = {0xa800u, 0xa824u, 0xa81bu, 0xa81cu, 0xa81du, 0xa81eu, 0xa81fu, 0xa820u,
                                      0xa821u, 0xa825u, 0xa82du,                             // tu6_emit_xs VS
                                      0x9b09u, 0xa008u, 0x931au, 0xa001u,                    // tu6_emit_vs
                                      0x9300u, 0x9307u, 0x8201u, 0x9b02u, 0xa802u, 0x930au, 0x820eu}; // tu6_emit_vpc
        for (uint32_t i = 0; i < p.link.sp_out_reg_count; ++i) want.push_back(0xa803u + i);
        for (uint32_t i = 0; i < p.link.sp_vpc_dst_count; ++i) want.push_back(0xa813u + i);
        const std::vector<uint32_t> kept = {0xa002u, 0xa003u, 0xa004u, 0xa005u, 0xa006u,
                                            0x930du, 0x9305u, 0x820au, 0x820bu};
        std::vector<uint32_t> want_all = want;
        want_all.insert(want_all.end(), kept.begin(), kept.end());
        std::sort(want_all.begin(), want_all.end());
        std::vector<uint32_t> got;
        for (const auto &r : bregs) got.push_back(r.first);
        std::sort(got.begin(), got.end());
        const bool dup = std::adjacent_find(got.begin(), got.end()) != got.end();
        CHECK(!dup && got == want_all, "binning register set: %u writes (dup=%d), want exactly %u",
              static_cast<unsigned>(got.size()), dup ? 1 : 0, static_cast<unsigned>(want_all.size()));
        for (uint32_t reg : want_all) {
            if (std::find(got.begin(), got.end(), reg) == got.end()) CHECK(false, "binning segment lacks 0x%04x", reg);
        }
        for (uint32_t reg : got) {
            if (std::find(want_all.begin(), want_all.end(), reg) == want_all.end())
                CHECK(false, "binning segment writes 0x%04x (not in the Turnip VS_BINNING set)", reg);
        }
        unsigned same = 0;
        for (const auto &br : bregs) {
            bool found = false;
            for (const auto &fr : fregs) {
                if (fr.first != br.first) continue;
                found = true;
                CHECK(fr.second == br.second, "0x%04x: binning 0x%08x, full SDS 0x%08x", br.first, br.second, fr.second);
                same += (fr.second == br.second) ? 1u : 0u;
            }
            CHECK(found, "0x%04x is not in the full SDS", br.first);
            const uint32_t g = br.first;
            const bool fs_side = (g >= 0xa980u && g <= 0xa99fu) || (g >= 0xa9c8u && g <= 0xa9cbu) ||
                                 (g >= 0x8800u && g <= 0x88ffu) || (g >= 0x9200u && g <= 0x9215u) ||
                                 g == 0x9311u || g == 0x9314u || g == 0x9317u;
            CHECK(!fs_side, "binning segment writes FS-side / _V2 register 0x%04x", g);
        }
        std::printf("%-34s full=%u dwords (%u regs) binning=%u dwords (%u regs: %u Turnip VS_BINNING + %u kept), "
                    "values equal to the full SDS: %u/%u\n",
                    "A840 binning SDS (blend pipe)", full_n, static_cast<unsigned>(fregs.size()), bin_n,
                    static_cast<unsigned>(bregs.size()), static_cast<unsigned>(want.size()),
                    static_cast<unsigned>(kept.size()), same, static_cast<unsigned>(bregs.size()));

        // 1b. the producer's stripped-VS desc (the binning variant placed 256 bytes into the VS
        // allocation, its own instruction size and branch stack) changes exactly SP_VS_BASE, SP_VS_INSTR_SIZE and
        // SP_VS_CNTL_0 of the segment, as Turnip's tu6_emit_xs(binning variant) does; nothing else moves.
        Pipe ps = p;
        ps.pl.vs_va += 256u;
        ps.pl.vs_instrlen = p.pl.vs_instrlen + 1u;
        ps.pl.vs_branchstack = p.pl.vs_branchstack + 2u;
        uint32_t sb[1024]{};
        uint32_t sb_n = 0;
        const NmEmitStatus sst =
            nm_pm4_a8xx_compile_pso_draw_state_binning(&ps.pl, &ps.mrt, &ps.link, &ps.ext2, sb, 1024u, &sb_n);
        CHECK(sst == NM_EMIT_OK && sb_n == bin_n, "stripped-VS segment rc=%d n=%u (binning %u)", static_cast<int>(sst),
              sb_n, bin_n);
        const auto sregs = reg_writes(std::vector<uint32_t>(sb, sb + sb_n));
        unsigned moved = 0;
        for (size_t i = 0; i < sregs.size() && i < bregs.size(); ++i) {
            CHECK(sregs[i].first == bregs[i].first, "stripped-VS segment register order differs at %u", (unsigned)i);
            if (sregs[i].second == bregs[i].second) continue;
            ++moved;
            const uint32_t g = sregs[i].first;
            CHECK(g == 0xa81cu || g == 0xa81du || g == 0xa824u || g == 0xa800u,
                  "stripped-VS segment changed 0x%04x", g);
            if (g == 0xa81cu)
                CHECK(sregs[i].second == static_cast<uint32_t>(ps.pl.vs_va), "SP_VS_BASE lo 0x%08x", sregs[i].second);
        }
        CHECK(moved >= 3u, "stripped-VS segment moved %u registers (want SP_VS_BASE, INSTR_SIZE, CNTL_0)", moved);
        std::printf("%-34s binning=%u dwords, %u registers follow the stripped VS (SP_VS_BASE / INSTR_SIZE / CNTL_0)\n",
                    "A840 binning SDS, stripped VS", sb_n, moved);
    }

    // 2. The binning pass of an A840 HW-VSC GMEM pass: SDS bind with and without a binning segment, and inline.
    const uint32_t sds_dw = full_n, bin_dw = on ? bin_n : 40u;
    const uint64_t bin_va = kSdsVa + static_cast<uint64_t>((sds_dw + 3u) & ~3u) * 4ULL;
    NmPm4BinvsStats b0{};
    nm_pm4_a8xx_get_binvs_stats(&b0);
    const BinvsBatchOut plain = binvs_batch(sds_dw, 0u);
    NmPm4BinvsStats b1{};
    nm_pm4_a8xx_get_binvs_stats(&b1);
    const BinvsBatchOut withbin = binvs_batch(sds_dw, bin_dw);
    NmPm4BinvsStats b2{};
    nm_pm4_a8xx_get_binvs_stats(&b2);
    const BinvsBatchOut inl0 = binvs_batch(0u, 0u);
    NmPm4BinvsStats b3{};
    nm_pm4_a8xx_get_binvs_stats(&b3);
    CHECK(plain.st == NM_EMIT_OK && withbin.st == NM_EMIT_OK && inl0.st == NM_EMIT_OK, "emit rc=%d/%d/%d [%s]",
          static_cast<int>(plain.st), static_cast<int>(withbin.st), static_cast<int>(inl0.st),
          nm_pm4_a8xx_last_error_detail());
    const unsigned sds_binds_plain = count_draw_state(plain, kSdsVa);
    const unsigned sds_binds_with = count_draw_state(withbin, kSdsVa);
    const unsigned bin_binds = count_draw_state(withbin, bin_va);
    const unsigned tex_plain = count_reg(plain, 0xa99eu), tex_with = count_reg(withbin, 0xa99eu);
    const unsigned pscntl_sds = count_reg(plain, 0xa980u), pscntl_inl = count_reg(inl0, 0xa980u);
    // Every full-state bind writes the FS prefetch once inline (plus one write outside the binds); the binning-pass
    // form never does, so prefetch writes - full SDS binds is the same in both batches and both modes.
    CHECK(tex_plain == sds_binds_plain + 1u && tex_with == sds_binds_with + 1u,
          "prefetch writes plain=%u with=%u vs full SDS binds %u/%u (+1 outside the binds)", tex_plain, tex_with,
          sds_binds_plain, sds_binds_with);
    if (!on) {
        // Word off: inline_args[4] is ignored, the stream is the same with or without it; no counter moves. The
        // binning pass binds the full SDS like the tiles (one bind in the binning IB, one in the tile body).
        CHECK(plain.ib1 == withbin.ib1 && plain.ib2 == withbin.ib2 && bin_binds == 0u,
              "word off: binning dwords changed the stream (ib1 %zu/%zu ib2 %zu/%zu, bin binds %u)",
              plain.ib1.size(), withbin.ib1.size(), plain.ib2.size(), withbin.ib2.size(), bin_binds);
        CHECK(sds_binds_plain >= 2u, "word off: full SDS bound in the binning pass and the tiles (%u)", sds_binds_plain);
        CHECK(b3.bin_sds_binds == b0.bin_sds_binds && b3.vs_only_binds == b0.vs_only_binds,
              "word off: binvs counters moved");
        std::printf("%-34s ib1=%zu ib2=%zu identical with inline_args[4]=%u: %d; full SDS binds %u; prefetch "
                    "writes %u; inline-pipeline SP_PS_CNTL_0 writes %u (SDS case %u)\n",
                    "A840 VSC pass, word off", plain.ib1.size(), plain.ib2.size(), bin_dw,
                    (plain.ib1 == withbin.ib1 && plain.ib2 == withbin.ib2) ? 1 : 0, sds_binds_plain, tex_plain,
                    pscntl_inl, pscntl_sds);
        return;
    }
    // Word on. Without a binning segment the binning pass emits the binning-pass state inline (vs_only) instead of
    // binding the full SDS; with one it binds that segment instead; the tiles keep the full SDS either way.
    CHECK(bin_binds == 1u && sds_binds_with == sds_binds_plain && sds_binds_plain >= 1u,
          "word on: binning pass binds the binning segment once (got %u); full SDS binds %u / %u (tiles only)",
          bin_binds, sds_binds_with, sds_binds_plain);
    CHECK(b1.vs_only_binds == b0.vs_only_binds + 1u && b1.bin_sds_binds == b0.bin_sds_binds,
          "no binning segment: one vs_only bind (%llu -> %llu)", static_cast<unsigned long long>(b0.vs_only_binds),
          static_cast<unsigned long long>(b1.vs_only_binds));
    CHECK(b2.bin_sds_binds == b1.bin_sds_binds + 1u && b2.vs_only_binds == b1.vs_only_binds,
          "with a binning segment: one bin_sds bind (%llu -> %llu)", static_cast<unsigned long long>(b1.bin_sds_binds),
          static_cast<unsigned long long>(b2.bin_sds_binds));
    CHECK(b3.vs_only_binds == b2.vs_only_binds + 1u, "inline pipeline: one vs_only bind in the binning pass");
    std::printf("%-34s ib1=%zu ib2=%zu (with-bin ib2=%zu); full SDS binds %u/%u (tiles), binning-segment binds %u; "
                "prefetch writes %u/%u; inline-pipeline SP_PS_CNTL_0 writes %u (SDS case %u)\n",
                "A840 VSC pass, word on", plain.ib1.size(), plain.ib2.size(), withbin.ib2.size(), sds_binds_plain,
                sds_binds_with, bin_binds, tex_plain, tex_with, pscntl_inl, pscntl_sds);
}

// Pipeline colour outputs the render pass leaves nil (off with NATIVE_METAL_UNBOUND_MRT=0, boot word
// nm-unbound-mrt=0). A BGRA8 pipeline in a pass whose colour_count is 0 (Metal allows a nil texture where the pipeline has a
// colour format; Apple GPUs drop those writes): word on, the pipeline is emitted with MRT0 as "no format" (RB / SP
// output masks 0) and inline, its pre-baked SDS (writes on) is not bound; with the colour attachment present, or with
// the word off, nothing changes. Register numbers of RB_PS_OUTPUT_MASK / SP_PS_OUTPUT_MASK are the ones the emitter's
// packers write.
std::vector<uint8_t> unbound_mrt_batch(uint32_t sds_dw, bool bound_color, uint32_t mode) {
    Pass k{mode, 256, 256, 2, NM_LOAD_ACTION_CLEAR};
    k.depth = true;   // the shape of a stencil-only / depth-only pass: a depth attachment and no colour
    std::vector<uint8_t> b = make_batch(k, true);
    auto *hdr = reinterpret_cast<NmCommandBatchHeader *>(b.data());
    auto *cmds = reinterpret_cast<NmCommandRecord *>(b.data() + hdr->commands_offset);
    for (uint32_t i = 0; i < hdr->command_count; ++i) {
        if (cmds[i].opcode == NM_CMD_BIND_RENDER_PIPELINE) {
            cmds[i].inline_args[2] = sds_dw ? kSdsVa : 0ULL;
            cmds[i].inline_args[3] = sds_dw;
        } else if (cmds[i].opcode == NM_CMD_BEGIN_PASS && !bound_color) {
            NmRenderPassBeginPayload rp{};
            uint8_t *at = b.data() + hdr->payload_offset + cmds[i].payload_offset;
            std::memcpy(&rp, at, sizeof(rp));
            rp.color_count = 0;
            rp.colors[0] = NmRenderPassAttachmentDesc{};
            std::memcpy(at, &rp, sizeof(rp));
        }
    }
    hdr->checksum = 0;
    const uint32_t crc = nm_command_batch_compute_checksum(b.data(), b.size());
    std::memcpy(b.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    return b;
}

void test_unbound_mrt(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    Pipe p = blend_pipe();
    uint32_t full[1024]{};
    uint32_t full_n = 0;
    const NmEmitStatus fst =
        nm_pm4_a8xx_compile_pso_draw_state(&p.pl, &p.mrt, &p.link, &p.ext2, full, 1024u, &full_n);
    CHECK(fst == NM_EMIT_OK && full_n > 0u, "full SDS rc=%d n=%u", static_cast<int>(fst), full_n);
    NmPm4T1Stats s0{};
    nm_pm4_a8xx_get_t1_stats(&s0);
    CHECK(s0.unbound_mrt_enabled == (on ? 1u : 0u), "t1 stats enabled=%u want %u", s0.unbound_mrt_enabled, on ? 1u : 0u);
    for (const uint32_t mode : {static_cast<uint32_t>(NM_RENDER_MODE_GMEM), static_cast<uint32_t>(NM_RENDER_MODE_SYSMEM)}) {
        for (const uint32_t sds_dw : {0u, full_n}) {
            NmPm4T1Stats a{}, b{}, c{};
            nm_pm4_a8xx_get_t1_stats(&a);
            std::vector<uint32_t> bound, nil;
            NmEmitStatus st1 = emit(kA840, true, unbound_mrt_batch(sds_dw, true, mode), &bound);
            nm_pm4_a8xx_get_t1_stats(&b);
            NmEmitStatus st2 = emit(kA840, true, unbound_mrt_batch(sds_dw, false, mode), &nil);
            nm_pm4_a8xx_get_t1_stats(&c);
            CHECK(st1 == NM_EMIT_OK && st2 == NM_EMIT_OK, "mode %u sds %u: emit rc=%d/%d [%s]", mode, sds_dw,
                  static_cast<int>(st1), static_cast<int>(st2), nm_pm4_a8xx_last_error_detail());
            const auto mask_vals = [](const std::vector<uint32_t> &w, uint32_t reg) {
                std::vector<uint32_t> v;
                for (const auto &r : reg_writes(w)) {
                    if (r.first == reg) v.push_back(r.second);
                }
                return v;
            };
            const auto nonzero = [](const std::vector<uint32_t> &v) {
                unsigned n = 0;
                for (uint32_t x : v) n += (x != 0u) ? 1u : 0u;
                return n;
            };
            const auto rb_n = mask_vals(nil, REG_A6XX_RB_PS_OUTPUT_MASK), sp_n = mask_vals(nil, REG_A6XX_SP_PS_OUTPUT_MASK);
            const auto rb_b = mask_vals(bound, REG_A6XX_RB_PS_OUTPUT_MASK), sp_b = mask_vals(bound, REG_A6XX_SP_PS_OUTPUT_MASK);
            BinvsBatchOut nil_o, bound_o;
            nil_o.ib1 = nil;
            bound_o.ib1 = bound;
            const unsigned sds_nil = count_draw_state(nil_o, kSdsVa), sds_bound = count_draw_state(bound_o, kSdsVa);
            // The pass with its colour attachment is the old stream with the word on or off.
            CHECK(b.unbound_mrt_binds == a.unbound_mrt_binds, "mode %u sds %u: bound-colour pass moved the counter", mode, sds_dw);
            if (sds_dw != 0u) CHECK(sds_bound >= 1u, "mode %u: SDS bound with a colour attachment (%u)", mode, sds_bound);
            if (sds_dw == 0u) CHECK(nonzero(rb_b) + nonzero(sp_b) >= 2u, "mode %u: bound pass has output masks on", mode);
            if (!on) {
                CHECK(c.unbound_mrt_binds == b.unbound_mrt_binds && c.unbound_mrt_sds_skips == b.unbound_mrt_sds_skips,
                      "word off: counters moved");
                if (sds_dw == 0u) CHECK(nonzero(rb_n) + nonzero(sp_n) >= 2u, "word off: nil-colour pass keeps the output masks on (old stream)");
                if (sds_dw != 0u) CHECK(sds_nil >= 1u, "word off: SDS still bound in the nil-colour pass (%u)", sds_nil);
            } else {
                // A GMEM pass is walked more than once (binning, tile body), so a pass counts one or more binds.
                CHECK(c.unbound_mrt_binds >= b.unbound_mrt_binds + 1u,
                      "mode %u sds %u: a masked bind is counted (%llu -> %llu)", mode, sds_dw,
                      static_cast<unsigned long long>(b.unbound_mrt_binds), static_cast<unsigned long long>(c.unbound_mrt_binds));
                CHECK((sds_dw != 0u) ? (c.unbound_mrt_sds_skips >= b.unbound_mrt_sds_skips + 1u) : (c.unbound_mrt_sds_skips == b.unbound_mrt_sds_skips),
                      "mode %u sds %u: SDS skip counter", mode, sds_dw);
                CHECK(!rb_n.empty() && !sp_n.empty() && nonzero(rb_n) == 0u && nonzero(sp_n) == 0u,
                      "mode %u sds %u: nil-colour pass writes output masks (%zu/%zu writes) all zero", mode, sds_dw,
                      rb_n.size(), sp_n.size());
                CHECK(sds_nil == 0u, "mode %u sds %u: pre-baked SDS bound in the nil-colour pass (%u)", mode, sds_dw, sds_nil);
            }
            std::printf("%-34s mode=%u sds=%u: masks bound pass rb=%zu/sp=%zu nonzero, nil pass rb=%u sp=%u nonzero, "
                        "SDS binds %u/%u, counter +%llu (sds skips +%llu)\n",
                        on ? "unbound MRT, word on" : "unbound MRT, word off", mode, sds_dw,
                        static_cast<size_t>(nonzero(rb_b)), static_cast<size_t>(nonzero(sp_b)), nonzero(rb_n), nonzero(sp_n),
                        sds_bound, sds_nil, static_cast<unsigned long long>(c.unbound_mrt_binds - b.unbound_mrt_binds),
                        static_cast<unsigned long long>(c.unbound_mrt_sds_skips - b.unbound_mrt_sds_skips));
        }
    }
}

// Bindless safety (NATIVE_METAL_BINDLESS_SAFE=1, boot word nm-bindless-safe=1; default off). The packers of the legal
// empty texture are word-independent; the stats report the word; with the word off (or on, in a stream that does not split
// an IB1) a pass emits the same stream as before.
void test_bindless_safe(bool on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    uint32_t a6[16], a8[16];
    for (uint32_t i = 0; i < 16; ++i) a6[i] = a8[i] = 0xdeadbeefu;
    CHECK(nm_a740_pack_null_texture_descriptor(a6) == NM_EMIT_OK, "A7XX null texture packs");
    CHECK(nm_a8xx_pack_null_texture_descriptor(a8) == NM_EMIT_OK, "A8XX null texture packs");
    CHECK(nm_chip_pack_null_texture_descriptor(kA840, a8) == NM_EMIT_OK, "per-chip null texture packs (A840)");
    // A6XX words: format 8_8_8_8 UNORM, every swizzle ZERO, buffer type, no base address, no extent.
    CHECK(((a6[0] & A6XX_TEX_MEMOBJ_0_FMT__MASK) >> A6XX_TEX_MEMOBJ_0_FMT__SHIFT) == static_cast<uint32_t>(FMT6_8_8_8_8_UNORM),
          "A7XX null texture: format word0 0x%08x", a6[0]);
    CHECK(((a6[0] & A6XX_TEX_MEMOBJ_0_SWIZ_X__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_X__SHIFT) == static_cast<uint32_t>(A6XX_TEX_ZERO) &&
          ((a6[0] & A6XX_TEX_MEMOBJ_0_SWIZ_W__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_W__SHIFT) == static_cast<uint32_t>(A6XX_TEX_ZERO),
          "A7XX null texture: swizzles are ZERO (word0 0x%08x)", a6[0]);
    CHECK(((a6[2] & A6XX_TEX_MEMOBJ_2_TYPE__MASK) >> A6XX_TEX_MEMOBJ_2_TYPE__SHIFT) == static_cast<uint32_t>(A6XX_TEX_BUFFER),
          "A7XX null texture: type word2 0x%08x", a6[2]);
    CHECK(a6[1] == 0u && a6[4] == 0u && a6[5] == 0u, "A7XX null texture: no extent, no base (w1 0x%x w4 0x%x w5 0x%x)", a6[1], a6[4], a6[5]);
    for (uint32_t i = 6; i < 16; ++i) CHECK(a6[i] == 0u, "A7XX null texture: word %u is 0x%08x", i, a6[i]);
    // A8XX: the A6XX descriptor above, re-encoded by the packer's own buffer-view path with an element address, is the
    // null descriptor but for word 0 (the element address); everything else (type, extent, format, swizzles, tile) is equal.
    uint32_t a8ref[16];
    CHECK(nm_a8xx_texture_descriptor_from_a6xx(a6, 0x1000u, a8ref) == NM_EMIT_OK, "A8XX re-encode of the A7XX null texture");
    CHECK(a8[0] == 0u && a8ref[0] == 0x1000u, "A8XX null texture: element address 0 (w0 0x%x, ref 0x%x)", a8[0], a8ref[0]);
    CHECK(a8[3] != 0u, "A8XX null texture: format word is set");
    for (uint32_t i = 1; i < 16; ++i) CHECK(a8[i] == a8ref[i], "A8XX null texture word %u is 0x%08x, the re-encoded A7XX one 0x%08x", i, a8[i], a8ref[i]);
    NmPm4T1Stats s{};
    nm_pm4_a8xx_get_t1_stats(&s);
    CHECK(s.bindless_safe_enabled == (on ? 1u : 0u), "t1 stats bindless_safe_enabled %u want %u", s.bindless_safe_enabled, on ? 1u : 0u);
    // A pass that does not split the IB1 re-emits nothing, word on or off.
    NmPm4T1Stats b0{};
    nm_pm4_a8xx_get_t1_stats(&b0);
    Pass k{static_cast<uint32_t>(NM_RENDER_MODE_GMEM), 256, 256, 2, NM_LOAD_ACTION_CLEAR};
    std::vector<uint32_t> words;
    const NmEmitStatus st = emit(kA840, true, make_batch(k, true), &words);
    NmPm4T1Stats b1{};
    nm_pm4_a8xx_get_t1_stats(&b1);
    CHECK(st == NM_EMIT_OK, "emit rc=%d [%s]", static_cast<int>(st), nm_pm4_a8xx_last_error_detail());
    CHECK(b1.bindless_restores == b0.bindless_restores && b1.bindless_slots_restored == b0.bindless_slots_restored,
          "a pass with one IB1 re-emitted bindless bases (%llu -> %llu)", static_cast<unsigned long long>(b0.bindless_restores),
          static_cast<unsigned long long>(b1.bindless_restores));
    std::printf("%-34s null texture A7XX w0 0x%08x w2 0x%08x, A8XX w1 0x%08x w3 0x%08x w4 0x%08x; stats word %u; restores +%llu\n",
                on ? "bindless safe, word on" : "bindless safe, word off", a6[0], a6[2], a8[1], a8[3], a8[4], s.bindless_safe_enabled,
                static_cast<unsigned long long>(b1.bindless_restores - b0.bindless_restores));
}

// Bindless descriptors held by the shader processors are thrown away at the start of an IB1 and, on A7XX and with mode 1,
// whenever a base changes. A8XX has SP_{CS,GFX}_BINDLESS_INVALIDATE for it, and SP_UPDATE_CNTL has no bindless bits there (Mesa
// a6xx.xml); A7XX is the other way round. `mode` is NM_A840_BINDLESS_INVALIDATE. The register numbers are Mesa's.
void test_bindless_invalidate(uint32_t mode) {
    constexpr uint32_t kUpdate = 0xab1fu, kCsInv = 0xa9c0u, kGfxInv = 0xab08u;
    constexpr uint32_t kUpdateCs = 0xffu << 9, kUpdateGfx = 0xffu << 17;  // A7XX fields CS_BINDLESS, GFX_BINDLESS
    constexpr uint64_t kTableVa[3] = {0x11b000000ULL, 0x11b010000ULL, 0x11b020000ULL};
    constexpr uint64_t kCsVa = 0x118300000ULL;
    std::vector<NmResourceDescriptor> ress = {make_res(1, NM_RES_SHADER_BINARY, kCsVa, 4096)};
    for (uint32_t i = 0; i < 3u; ++i) ress.push_back(make_res(2u + i, NM_RES_BUFFER, kTableVa[i], 4096));
    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    NmCommandRecord bind{};
    bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
    bind.resource_count = 1;
    bind.inline_args[0] = kCsVa;
    bind.inline_args[1] = 2;
    bind.inline_args[2] = 4;
    bind.inline_args[4] = 1;
    rels.push_back(NmRelocEntry{0, 0, 0, kCsVa, 4, 0});
    cmds.push_back(bind);
    // One dispatch that carries its table, then a table bound on its own (slot 1) in front of a second dispatch.
    for (uint32_t i = 0; i < 2u; ++i) {
        if (i == 1u) {
            NmCommandRecord table{};
            table.opcode = NM_CMD_SET_COMPUTE_BINDLESS;
            table.resource_start = 3;
            table.resource_count = 1;
            table.inline_args[0] = 1;
            table.inline_args[1] = kTableVa[2];
            rels.push_back(NmRelocEntry{static_cast<uint32_t>(cmds.size()), 3, 0, kTableVa[2], 1, 0});
            cmds.push_back(table);
        }
        NmCommandRecord disp{};
        disp.opcode = NM_CMD_DISPATCH_COMPUTE;
        disp.resource_start = 1u + i;
        disp.resource_count = 1;
        disp.inline_args[0] = 1ULL | (1ULL << 32);
        disp.inline_args[1] = 1ULL;
        disp.inline_args[2] = 8ULL | (8ULL << 32);
        disp.inline_args[3] = 1ULL;
        disp.inline_args[4] = kTableVa[i];
        rels.push_back(NmRelocEntry{static_cast<uint32_t>(cmds.size()), 1u + i, 0, kTableVa[i], 1, 0});
        cmds.push_back(disp);
    }
    const std::vector<uint8_t> compute = build_batch(cmds, ress, rels, {});

    // A render pass: tables for the vertex and the fragment stage in front of draw 0, another fragment table before draw 1.
    Pass k{static_cast<uint32_t>(NM_RENDER_MODE_SYSMEM), 256, 256, 2, NM_LOAD_ACTION_CLEAR};
    k.tables = {{0u, 0u, kTableVa[0]}, {0u, 1u, kTableVa[1]}, {1u, 1u, kTableVa[2]}};
    const std::vector<uint8_t> render = make_batch(k, false);

    for (const uint32_t chip : {0x44030a20u, 0x44050a31u}) {
        const bool gen8 = true;
        for (const bool is_render : {false, true}) {
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(chip, gen8, is_render ? render : compute, &words);
            CHECK(st == NM_EMIT_OK, "chip 0x%x %s: emit rc=%d [%s]", chip, is_render ? "render" : "compute", static_cast<int>(st),
                  gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
            unsigned cs_inv = 0, gfx_inv = 0, upd_cs = 0, upd_gfx = 0, upd_zero = 0;
            for (const auto &[reg, val] : reg_writes(words)) {
                cs_inv += reg == kCsInv && val == 1u;
                gfx_inv += reg == kGfxInv && val == 1u;
                upd_cs += reg == kUpdate && (val & kUpdateCs) == kUpdateCs;
                upd_gfx += reg == kUpdate && (val & kUpdateGfx) == kUpdateGfx;
                upd_zero += reg == kUpdate && val == 0u;
            }
            // At the start of the IB1 both pipes; then one per change of tables: three for compute (two dispatches and the
            // table on its own), two for the draws (the two tables of draw 0 share one).
            const unsigned changes = is_render ? 2u : 3u;
            const unsigned start = (gen8 && mode == 0u) ? 0u : 1u;
            const unsigned bound = (gen8 && mode != 1u) ? 0u : changes;
            const unsigned want_cs = start + (is_render ? 0u : bound), want_gfx = start + (is_render ? bound : 0u);
            const unsigned want_zero = (gen8 && mode != 1u) ? changes : 0u;
            CHECK((gen8 ? cs_inv : upd_cs) == want_cs && (gen8 ? gfx_inv : upd_gfx) == want_gfx &&
                      (gen8 ? upd_cs + upd_gfx : cs_inv + gfx_inv) == 0u && upd_zero == want_zero,
                  "chip 0x%x %s: invalidations cs %u gfx %u, SP_UPDATE_CNTL cs %u gfx %u empty %u; want cs %u gfx %u empty %u",
                  chip, is_render ? "render" : "compute", cs_inv, gfx_inv, upd_cs, upd_gfx, upd_zero, want_cs, want_gfx,
                  want_zero);
        }
    }
}

// A byte-exact copy uses the 2D engine with a format that keeps every bit pattern: SNORM as UNORM, RGB9E5 as a 32-bit
// integer, and an integer colour type for every integer format (RGB10A2Uint included).
void test_copy_formats() {
    constexpr uint64_t kBuf = 0x0000000120000000ULL, kTex = 0x0000000121000000ULL;
    struct Case {
        const char *name;
        uint16_t fmt;
        uint32_t cpp, hw_fmt, ifmt, out_type;
    };
    const Case cases[] = {
        {"R8Snorm", NM_FMT_R8_SNORM, 1, FMT6_8_UNORM, R2D_UNORM8, OUTPUT_IFMT_2D_FLOAT},
        {"R16Snorm", NM_FMT_R16_SNORM, 2, FMT6_16_UNORM, R2D_FLOAT32, OUTPUT_IFMT_2D_FLOAT},
        {"RG16Snorm", NM_FMT_RG16_SNORM, 4, FMT6_16_16_UNORM, R2D_FLOAT32, OUTPUT_IFMT_2D_FLOAT},
        {"RGBA16Snorm", NM_FMT_RGBA16_SNORM, 8, FMT6_16_16_16_16_UNORM, R2D_FLOAT32, OUTPUT_IFMT_2D_FLOAT},
        {"RGB9E5Float", NM_FMT_RGB9E5_FLOAT, 4, FMT6_32_UINT, R2D_INT32, OUTPUT_IFMT_2D_UINT},
        {"RGB10A2Uint", NM_FMT_RGB10A2_UINT, 4, FMT6_10_10_10_2_UINT, R2D_INT16, OUTPUT_IFMT_2D_UINT},
        {"RGB10A2Unorm", NM_FMT_RGB10A2_UNORM, 4, FMT6_10_10_10_2_UNORM_DEST, R2D_FLOAT16, OUTPUT_IFMT_2D_FLOAT},
        {"GBGR422", NM_FMT_GBGR422, 2, FMT6_8_8_UNORM, R2D_UNORM8, OUTPUT_IFMT_2D_FLOAT},
        {"BGRA8Unorm", NM_FMT_BGRA8_UNORM, 4, FMT6_8_8_8_8_UNORM, R2D_UNORM8, OUTPUT_IFMT_2D_FLOAT},
    };
    for (const Case &c : cases) {
        const uint32_t pitch = 64u * c.cpp;
        const uint64_t bytes = static_cast<uint64_t>(pitch) * 16u;
        for (int kind = 0; kind < 3; ++kind) { // buffer to texture, texture to buffer, texture to texture
            NmCommandRecord r{};
            r.resource_count = 2;
            std::vector<uint8_t> payload;
            if (kind < 2) {
                NmBufferTextureCopyPayload p{};
                p.buf_va = kBuf;
                p.tex_va = kTex;
                p.tex_size_bytes = bytes;
                p.buf_bytes_per_row = p.tex_bytes_per_row = pitch;
                p.tex_width = p.copy_width = 64;
                p.tex_height = p.copy_height = 16;
                p.pixel_format = c.fmt;
                p.tex_layout = NM_LAYOUT_LINEAR;
                payload.resize(sizeof p);
                std::memcpy(payload.data(), &p, sizeof p);
                r.opcode = kind == 0 ? NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE : NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER;
                r.payload_bytes = sizeof p;
                r.inline_args[0] = kBuf;
                r.inline_args[1] = kTex;
            } else {
                r.opcode = NM_CMD_BLIT_COPY_TEXTURE;
                r.inline_args[0] = kBuf;
                r.inline_args[1] = kTex;
                r.inline_args[2] = 64ULL | (16ULL << 32);
                r.inline_args[3] = static_cast<uint64_t>(pitch) | (static_cast<uint64_t>(pitch) << 32);
                r.inline_args[4] = static_cast<uint64_t>(c.fmt) | (static_cast<uint64_t>(c.fmt) << 16) |
                                   (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32) |
                                   (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48);
            }
            const std::vector<NmResourceDescriptor> ress = {
                make_res(1, kind < 2 ? NM_RES_BUFFER : NM_RES_TEXTURE_2D, kBuf, bytes, kind < 2 ? static_cast<uint16_t>(NM_FMT_NONE) : static_cast<uint16_t>(c.fmt),
                         64, 16, pitch),
                make_res(2, NM_RES_TEXTURE_2D, kTex, bytes, c.fmt, 64, 16, pitch),
            };
            const std::vector<NmRelocEntry> rels = {NmRelocEntry{0, 0, 0, kBuf, 1, 0}, NmRelocEntry{0, 1, 0, kTex, 2, 0}};
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(0x44030a20u, true, build_batch({r}, ress, rels, payload), &words);
            CHECK(st == NM_EMIT_OK, "copyfmt %s kind %d: emit rc=%d [%s]", c.name, kind, static_cast<int>(st),
                  nm_pm4_a8xx_last_error_detail());
            if (st != NM_EMIT_OK) continue;
            uint32_t dst = 0, blt = 0, out = 0;
            for (const auto &w : reg_writes(words)) {
                if (w.first == REG_A6XX_RB_A2D_DEST_BUFFER_INFO) dst = w.second;
                if (w.first == REG_A6XX_RB_A2D_BLT_CNTL) blt = w.second;
                if (w.first == REG_A7XX_SP_A2D_OUTPUT_INFO) out = w.second;
            }
            const uint32_t dst_fmt = (dst & A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__MASK) >>
                                     A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__SHIFT;
            const uint32_t ifmt = (blt & A6XX_RB_A2D_BLT_CNTL_IFMT__MASK) >> A6XX_RB_A2D_BLT_CNTL_IFMT__SHIFT;
            const uint32_t out_type = (out & A6XX_SP_A2D_OUTPUT_INFO_IFMT_TYPE__MASK) >> A6XX_SP_A2D_OUTPUT_INFO_IFMT_TYPE__SHIFT;
            CHECK(dst_fmt == c.hw_fmt && ifmt == c.ifmt && out_type == c.out_type,
                  "copyfmt %s kind %d: format 0x%x ifmt %u type %u, want 0x%x %u %u", c.name, kind, dst_fmt, ifmt, out_type,
                  c.hw_fmt, c.ifmt, c.out_type);
        }
    }
}

// Copies of one aspect of Depth24Stencil8: the stencil is a byte per pixel in the buffer (A8), and a write to the texture
// blends the other aspect back in. Expected values: Mesa tu_clear_blit.cc fixup_src_format, r2d_setup_common.
void test_copy_d24s8_aspects() {
    constexpr uint64_t kBuf = 0x0000000120000000ULL, kTex = 0x0000000121000000ULL;
    NmA740Tiled63Layout l{};
    CHECK(nm_a740_compute_tiled63_layout(64, 16, NM_FMT_DEPTH24_STENCIL8, 1, 1, &l) == NM_EMIT_OK, "d24s8 layout");
    struct Case {
        bool b2t;
        uint32_t flags, buf_pitch, src_fmt, dst_fmt, pixel_cntl;
    };
    const uint32_t keep_stencil = pack_A6XX_RB_A2D_PIXEL_CNTL({.pixel_op = PIXEL_OP_BLENDING, .color_src_factor = FACTOR_ONE,
                                                               .alpha_dst_factor = FACTOR_ONE}).value;
    const uint32_t keep_depth = pack_A6XX_RB_A2D_PIXEL_CNTL({.pixel_op = PIXEL_OP_BLENDING, .color_dst_factor = FACTOR_ONE,
                                                             .alpha_src_factor = FACTOR_ONE}).value;
    const Case cases[] = {
        {false, 0, 256, FMT6_8_8_8_8_UNORM, FMT6_8_8_8_8_UNORM, 0},
        {false, NM_BUFFER_TEXTURE_COPY_DEPTH_ASPECT, 256, FMT6_8_8_8_8_UNORM, FMT6_8_8_8_8_UNORM, 0},
        {false, NM_BUFFER_TEXTURE_COPY_STENCIL_ASPECT, 64, FMT6_8_8_8_8_UNORM, FMT6_A8_UNORM, 0},
        {true, NM_BUFFER_TEXTURE_COPY_DEPTH_ASPECT, 256, FMT6_8_8_8_8_UNORM, FMT6_8_8_8_8_UNORM, keep_stencil},
        {true, NM_BUFFER_TEXTURE_COPY_STENCIL_ASPECT, 64, FMT6_A8_UNORM, FMT6_8_8_8_8_UNORM, keep_depth},
    };
    for (const Case &c : cases) {
        NmBufferTextureCopyPayload p{};
        p.buf_va = kBuf;
        p.tex_va = kTex;
        p.tex_size_bytes = l.total_bo_bytes;
        p.buf_bytes_per_row = c.buf_pitch;
        p.tex_bytes_per_row = l.pixel_pitch;
        p.tex_width = p.copy_width = 64;
        p.tex_height = p.copy_height = 16;
        p.pixel_format = NM_FMT_DEPTH24_STENCIL8;
        p.tex_layout = NM_LAYOUT_TILED_6_3;
        p.flags = c.flags;
        std::vector<uint8_t> payload(sizeof p);
        std::memcpy(payload.data(), &p, sizeof p);
        NmCommandRecord r{};
        r.opcode = c.b2t ? NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE : NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER;
        r.resource_count = 2;
        r.payload_bytes = sizeof p;
        r.inline_args[0] = kBuf;
        r.inline_args[1] = kTex;
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_BUFFER, kBuf, 64 * 16 * 4, NM_FMT_NONE, 0, 0, 0),
            make_res(2, NM_RES_TEXTURE_2D, kTex, l.total_bo_bytes, NM_FMT_DEPTH24_STENCIL8, 64, 16, l.pixel_pitch),
        };
        ress[1].layout = NM_LAYOUT_TILED_6_3;
        const std::vector<NmRelocEntry> rels = {NmRelocEntry{0, 0, 0, kBuf, 1, 0}, NmRelocEntry{0, 1, 0, kTex, 2, 0}};
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(0x44030a20u, true, build_batch({r}, ress, rels, payload), &words);
        CHECK(st == NM_EMIT_OK, "d24s8 b2t %d flags %u: emit rc=%d", c.b2t, c.flags, static_cast<int>(st));
        uint32_t src = ~0u, dst = ~0u, cntl = ~0u;
        for (const auto &w : reg_writes(words)) {
            if (w.first == TPL1_A2D_SRC_TEXTURE_INFO(A8XX, .color_format = FMT6_A8_UNORM).reg) src = w.second & 0xffu;
            if (w.first == REG_A6XX_RB_A2D_DEST_BUFFER_INFO) dst = w.second & 0xffu;
            if (w.first == REG_A6XX_RB_A2D_PIXEL_CNTL) cntl = w.second;
        }
        CHECK(src == c.src_fmt && dst == c.dst_fmt && cntl == c.pixel_cntl,
              "d24s8 b2t %d flags %u: source 0x%x destination 0x%x blend 0x%x, want 0x%x 0x%x 0x%x", c.b2t, c.flags, src, dst,
              cntl, c.src_fmt, c.dst_fmt, c.pixel_cntl);
    }
}

// The clear of a Depth24Stencil8 plane in front of a sysmem pass writes RGBA8 with bytes as the clear value, and blends the
// aspect that is loaded back in. Expected values: Mesa tu_clear_blit.cc blit_base_format, format_to_ifmt, r2d_setup_common.
void test_clear_d24s8() {
    struct Case {
        bool load_depth, load_stencil;
        uint32_t pixel_cntl;
    };
    const uint32_t keep_stencil = pack_A6XX_RB_A2D_PIXEL_CNTL({.pixel_op = PIXEL_OP_BLENDING, .color_src_factor = FACTOR_ONE,
                                                               .alpha_dst_factor = FACTOR_ONE}).value;
    const uint32_t keep_depth = pack_A6XX_RB_A2D_PIXEL_CNTL({.pixel_op = PIXEL_OP_BLENDING, .color_dst_factor = FACTOR_ONE,
                                                             .alpha_src_factor = FACTOR_ONE}).value;
    for (const Case &c : {Case{false, false, 0}, Case{false, true, keep_stencil}, Case{true, false, keep_depth}}) {
        Pass k{NM_RENDER_MODE_SYSMEM, 32, 8, 1, NM_LOAD_ACTION_LOAD, false, true};
        k.depth_fmt = NM_FMT_DEPTH24_STENCIL8;
        k.stencil_test = true;
        k.depth_load = c.load_depth;
        k.stencil_load = c.load_stencil;
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(0x44050a31u, true, make_batch(k), &words);
        CHECK(st == NM_EMIT_OK, "d24s8 clear: emit rc=%d", static_cast<int>(st));
        uint32_t dst = ~0u, blt = ~0u, cntl = ~0u, color[4] = {};
        for (const auto &w : reg_writes(words)) {
            if (w.first == REG_A6XX_RB_A2D_DEST_BUFFER_INFO) dst = w.second;
            if (w.first == REG_A6XX_RB_A2D_BLT_CNTL) blt = w.second;
            if (w.first == REG_A6XX_RB_A2D_PIXEL_CNTL) cntl = w.second;
            if (w.first >= REG_A6XX_RB_A2D_CLEAR_COLOR_DW0 && w.first < REG_A6XX_RB_A2D_CLEAR_COLOR_DW0 + 4u) {
                color[w.first - REG_A6XX_RB_A2D_CLEAR_COLOR_DW0] = w.second;
            }
        }
        const uint32_t want_blt = pack_A6XX_RB_A2D_BLT_CNTL({.solid_color = true, .color_format = FMT6_8_8_8_8_UNORM,
                                                             .mask = 0xfu, .ifmt = R2D_UNORM8, .raster_mode = TYPE_TILED}).value;
        CHECK((dst & 0xffu) == FMT6_8_8_8_8_UNORM && blt == want_blt && cntl == c.pixel_cntl,
              "d24s8 clear, load depth %d stencil %d: destination 0x%x control 0x%x blend 0x%x, want 0x%x 0x%x 0x%x",
              c.load_depth, c.load_stencil, dst & 0xffu, blt, cntl, FMT6_8_8_8_8_UNORM, want_blt, c.pixel_cntl);
        CHECK((color[0] & 0xffu) == 0xffu && (color[1] & 0xffu) == 0xffu && (color[2] & 0xffu) == 0xffu && color[3] == 0x5Au,
              "d24s8 clear value 0x%x 0x%x 0x%x 0x%x", color[0], color[1], color[2], color[3]);
    }
    // In tile memory (here the clear of samples in front of the pass) the clear is one of RGBA8, the store one of depth.
    Pass k{NM_RENDER_MODE_SYSMEM, 32, 8, 1, NM_LOAD_ACTION_LOAD, false, true};
    k.depth_fmt = NM_FMT_DEPTH24_STENCIL8;
    k.stencil_test = true;
    k.samples = 4;
    std::vector<uint32_t> words, formats;
    CHECK(emit(0x44050a31u, true, make_batch(k), &words) == NM_EMIT_OK, "d24s8 4x clear: emit");
    for (const auto &w : reg_writes(words)) {
        if (w.first != REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO) continue;
        formats.push_back((w.second & A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT__MASK) >>
                          A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT__SHIFT);
    }
    CHECK((formats == std::vector<uint32_t>{FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8, FMT6_Z24_UNORM_S8_UINT}),
          "d24s8 4x clear: %zu tile operations, first formats 0x%x 0x%x", formats.size(), formats.empty() ? 0u : formats[0],
          formats.size() < 2u ? 0u : formats[1]);
}

// FLOAT of the vertex fetch: off only where an integer format feeds an integer shader input.
void test_vertex_conversion() {
    const struct {
        uint32_t format;
        bool integer;
    } formats[] = {{NM_VTX_FMT_FLOAT2, false},      {NM_VTX_FMT_USHORT2_NORM, false}, {NM_VTX_FMT_UCHAR4, true},
                   {NM_VTX_FMT_CHAR4, true},        {NM_VTX_FMT_USHORT2, true},       {NM_VTX_FMT_SHORT2, true},
                   {NM_VTX_FMT_UINT, true},         {NM_VTX_FMT_INT4, true},          {NM_VTX_FMT_HALF4, false},
                   {NM_VTX_FMT_RG11B10_FLOAT, false}};
    for (const auto &f : formats) {
        uint32_t fetch[2] = {}, dest[2] = {};
        for (const bool float_input : {false, true}) {
            Pass p{NM_RENDER_MODE_SYSMEM, 16, 16, 1, NM_LOAD_ACTION_CLEAR};
            p.vertex_buffer = true;
            p.vertex_format = f.format;
            p.vertex_dst = 0xF04u | (float_input ? NM_VTX_DST_FLOAT_INPUT : 0u);
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(0x44030a20u, true, make_batch(p), &words);
            CHECK(st == NM_EMIT_OK, "vertex format %u: emit rc=%d", f.format, static_cast<int>(st));
            for (const auto &w : reg_writes(words)) {
                if (w.first == REG_A6XX_VFD_FETCH_INSTR_INSTR(0)) fetch[float_input] = w.second;
                if (w.first == REG_A6XX_VFD_DEST_CNTL_INSTR(0)) dest[float_input] = w.second;
            }
        }
        const uint32_t flt = A6XX_VFD_FETCH_INSTR_INSTR_FLOAT;
        CHECK(((fetch[0] & flt) != 0u) == !f.integer, "vertex format %u to an integer input: 0x%x", f.format, fetch[0]);
        CHECK(fetch[1] == (fetch[0] | flt), "vertex format %u to a float input: 0x%x, was 0x%x", f.format, fetch[1], fetch[0]);
        CHECK(dest[1] == dest[0], "vertex format %u: destination 0x%x / 0x%x", f.format, dest[0], dest[1]);
    }
}

void test_vertex_step() {
    for (const uint32_t step : {0u, 1u, 3u}) {
        Pass p{NM_RENDER_MODE_SYSMEM, 16, 16, 1, NM_LOAD_ACTION_CLEAR};
        p.vertex_buffer = true;
        p.vertex_step = step;
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(0x44030a20u, true, make_batch(p), &words);
        CHECK(st == NM_EMIT_OK, "vstep %u: emit rc=%d", step, static_cast<int>(st));
        uint32_t instr = 0, rate = 0;
        for (const auto &w : reg_writes(words)) {
            if (w.first == REG_A6XX_VFD_FETCH_INSTR_INSTR(0)) instr = w.second;
            if (w.first == REG_A6XX_VFD_FETCH_INSTR_STEP_RATE(0)) rate = w.second;
        }
        CHECK(((instr & A6XX_VFD_FETCH_INSTR_INSTR_INSTANCED) != 0u) == (step != 0u) && rate == (step ? step : 1u),
              "vstep %u: instruction 0x%x step rate %u", step, instr, rate);
    }
}

// A pass with a render target array: one A2D clear for each layer of the colour and of the depth target, each at the
// layer distance the payload gives, and the same distance and layer count in the registers of the draws.
void test_layered() {
    constexpr uint32_t kLayers = 5, kPitch = 4096;
    NmA740Tiled63Layout dl{};
    CHECK(nm_a740_compute_tiled63_layout(16, 16, NM_FMT_DEPTH32_FLOAT, 1, 1, &dl) == NM_EMIT_OK, "layered depth layout");
    for (uint32_t layers : {0u, kLayers}) {
        Pass k{NM_RENDER_MODE_SYSMEM, 16, 16, 1, NM_LOAD_ACTION_CLEAR};
        k.depth = true;
        k.layers = layers;
        k.layer_pitch = kPitch;
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(0x44050a31u, true, make_batch(k), &words);
        CHECK(st == NM_EMIT_OK, "layered %u: emit rc=%d", layers, static_cast<int>(st));
        std::vector<uint64_t> bases;
        uint32_t array_size = ~0u, array_pitch = ~0u, blits = 0, lo = 0;
        for (const auto &r : reg_writes(words)) {
            if (r.first == REG_A6XX_RB_A2D_DEST_BUFFER_BASE) lo = r.second;
            if (r.first == REG_A6XX_RB_A2D_DEST_BUFFER_BASE + 1u) bases.push_back(lo | (static_cast<uint64_t>(r.second) << 32));
            if (r.first == GRAS_CL_ARRAY_SIZE(A8XX, .gras_cl_array_size = 0).reg) array_size = r.second;
            if (r.first == REG_A6XX_RB_MRT_ARRAY_PITCH(0)) array_pitch = r.second;
        }
        for (const Op &op : decode_pkt7(words)) blits += (op.opcode == CP_BLIT);
        std::vector<uint64_t> want;
        for (uint32_t i = 0; i < std::max(layers, 1u); ++i) want.push_back(kColorVa + static_cast<uint64_t>(i) * kPitch);
        for (uint32_t i = 0; i < std::max(layers, 1u); ++i) want.push_back(kDepthVa + static_cast<uint64_t>(i) * dl.layer_size);
        CHECK(bases == want, "layered %u: %zu clears, want %zu, or at other addresses", layers, bases.size(), want.size());
        CHECK(blits == want.size(), "layered %u: %u CP_BLIT, want %zu", layers, blits, want.size());
        CHECK(array_size == (layers ? layers - 1u : 0u), "layered %u: GRAS_CL_ARRAY_SIZE %u", layers, array_size);
        CHECK(array_pitch == (layers ? kPitch : 16u * 4u * 16u) >> 6, "layered %u: RB_MRT_ARRAY_PITCH 0x%x", layers, array_pitch);
    }
}

// A multisample pass with a render target array: the 2D engine cannot clear samples, so a tile clear and store of every
// layer goes first, and at the end every layer is resolved into its own layer of the target.
void test_layered_msaa() {
    constexpr uint32_t kLayers = 3, kPitch = 8192, kResolvePitch = 4096;
    NmA740Tiled63Layout dl{};
    CHECK(nm_a740_compute_tiled63_layout(16, 16, NM_FMT_DEPTH32_FLOAT, 4, 1, &dl) == NM_EMIT_OK, "layered 4x depth layout");
    for (uint32_t layers : {0u, kLayers}) {
        Pass k{NM_RENDER_MODE_SYSMEM, 16, 16, 1, NM_LOAD_ACTION_CLEAR};
        k.samples = 4;
        k.resolve = true;
        k.depth = true;
        k.layers = layers;
        k.layer_pitch = kPitch;
        k.resolve_pitch = kResolvePitch;
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(0x44050a31u, true, make_batch(k), &words);
        CHECK(st == NM_EMIT_OK, "layered 4x %u: emit rc=%d [%s]", layers, static_cast<int>(st), nm_pm4_a8xx_last_error_detail());
        std::map<uint32_t, uint32_t> now;
        std::vector<uint64_t> stores, sources, targets;
        for (const auto &r : reg_writes(words)) {
            now[r.first] = r.second;
            auto base = [&](uint32_t hi) { return now[hi - 1u] | (static_cast<uint64_t>(r.second) << 32); };
            if (r.first == REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE + 1u) stores.push_back(base(r.first));
            if (r.first == 0xb2c3u) sources.push_back(base(r.first));  // TPL1_A2D_SRC_TEXTURE_BASE
            if (r.first == REG_A6XX_RB_A2D_DEST_BUFFER_BASE + 1u) targets.push_back(base(r.first));
        }
        std::vector<uint64_t> want_stores, want_sources, want_targets;
        for (uint64_t i = 0; i < std::max(layers, 1u); ++i) {
            want_stores.push_back(kColorVa + i * kPitch);
            want_stores.push_back(kDepthVa + i * dl.layer_size);
            want_sources.push_back(kColorVa + i * kPitch);
            want_targets.push_back(kResolveVa + i * kResolvePitch);
        }
        CHECK(stores == want_stores, "layered 4x %u: %zu stores of cleared tiles, want %zu, or to other addresses", layers,
              stores.size(), want_stores.size());
        CHECK(sources == want_sources && targets == want_targets, "layered 4x %u: %zu resolves, want %zu, or at other addresses",
              layers, targets.size(), want_targets.size());
    }
}

// Sample positions of a multisample pass: in effect at its draws with location_enable, and off in a pass without them.
void test_sample_positions() {
    const uint32_t gras_cntl = GRAS_SC_MSAA_SAMPLE_POS_CNTL(A8XX, .location_enable = true).reg;
    const uint32_t gras_pos = GRAS_SC_PROGRAMMABLE_MSAA_POS_0(A8XX, .dword = 0).reg;
    const uint32_t rb_cntl = A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = true).reg;
    const uint32_t rb_pos = A6XX_RB_PROGRAMMABLE_MSAA_POS_0(.dword = 0).reg;
    for (uint32_t mode : {NM_RENDER_MODE_SYSMEM, NM_RENDER_MODE_GMEM}) {
        for (uint32_t samples : {4u, 8u}) {
            for (bool own : {false, true}) {
                Pass k{mode, 1024, 1024, 8, NM_LOAD_ACTION_CLEAR};
                k.samples = samples;
                k.own_positions = own;
                k.positions = samples == 8u ? 0x1122334455667788ULL : 0x000000004F8213A6ULL;
                std::vector<uint32_t> words;
                const NmEmitStatus st = emit(0x44050a31u, true, make_batch(k), &words);
                CHECK(st == NM_EMIT_OK, "positions mode %u %ux: emit rc=%d [%s]", mode, samples, static_cast<int>(st),
                      nm_pm4_a8xx_last_error_detail());
                std::map<uint32_t, uint32_t> last;
                for (const auto &r : reg_writes(words)) last[r.first] = r.second;
                CHECK(last.count(gras_cntl) && (last[gras_cntl] & 2u) == (own ? 2u : 0u), "positions mode %u %ux own %d: GRAS cntl 0x%x",
                      mode, samples, own, last[gras_cntl]);
                CHECK(last.count(rb_cntl) && (last[rb_cntl] & 2u) == (own ? 2u : 0u), "positions mode %u %ux own %d: RB cntl 0x%x", mode,
                      samples, own, last[rb_cntl]);
                for (uint32_t base : {gras_pos, rb_pos}) {
                    CHECK(last.count(base) == (own ? 1u : 0u), "positions mode %u %ux own %d: register 0x%x", mode, samples, own, base);
                    if (own) {
                        CHECK(last[base] == static_cast<uint32_t>(k.positions) &&
                                  last[base + 1u] == static_cast<uint32_t>(k.positions >> 32u),
                              "positions mode %u %ux: 0x%x 0x%x in 0x%x", mode, samples, last[base], last[base + 1u], base);
                    }
                }
            }
        }
    }
}

// The samples a pipeline leaves out are the zeros of RB_BLEND_CNTL.SAMPLE_MASK (bits 31:16; Turnip's tu6_emit_blend). Such a
// draw is no early-Z draw and does not write LRZ, because the samples it leaves out keep their depth.
void test_sample_mask() {
    const uint32_t blend_cntl = A6XX_RB_BLEND_CNTL(.sample_mask = 0u).reg;
    const uint32_t z_plane = A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_EARLY_Z).reg;
    for (uint32_t mode : {NM_RENDER_MODE_SYSMEM, NM_RENDER_MODE_GMEM}) {
        for (uint32_t masked : {0u, 0x2u, 0xFu}) {
            Pass k{mode, 1024, 1024, 8, NM_LOAD_ACTION_CLEAR};
            k.samples = 4;
            k.depth = true;
            k.masked_samples = masked;
            std::vector<uint32_t> words, tile;
            const NmEmitStatus st = emit(0x44050a31u, true, make_batch(k), &words, nullptr, &tile);
            CHECK(st == NM_EMIT_OK, "sample mask mode %u: emit rc=%d [%s]", mode, static_cast<int>(st),
                  nm_pm4_a8xx_last_error_detail());
            uint32_t pipes = 0, early = 0, late = 0, writes = 0;
            for (const auto &r : reg_writes(tile.empty() ? words : tile)) {   // the draws of a tiled pass are in the second one
                if (r.first == blend_cntl && (r.second >> 16u) == (0xFFFFu & ~masked)) ++pipes;
                if (r.first == z_plane) ((r.second & 3u) == A6XX_EARLY_Z ? early : late)++;
                if (r.first == kRegLrzCntl && (r.second & A8XX_GRAS_LRZ_CNTL_LRZ_WRITE) != 0u) ++writes;
            }
            CHECK(pipes != 0u, "sample mask mode %u, samples 0x%x left out: the mask is not in RB_BLEND_CNTL", mode, masked);
            CHECK(masked == 0u ? early != 0u : late != 0u && writes == 0u,
                  "sample mask mode %u, samples 0x%x left out: %u early-Z, %u other states, %u LRZ writes", mode, masked, early,
                  late, writes);
        }
    }
}

// A tiled resolve of an sRGB target is an averaging blit (linear light); a UNORM one the resolve event, which averages codes.
void test_srgb_tile_resolve() {
    for (uint32_t fmt : {NM_FMT_BGRA8_UNORM, NM_FMT_BGRA8_UNORM_SRGB}) {
        Pass k{NM_RENDER_MODE_GMEM, 1024, 1024, 8, NM_LOAD_ACTION_CLEAR};
        k.samples = 4;
        k.resolve = true;
        k.color_fmt = fmt;
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(0x44050a31u, true, make_batch(k), &words);
        CHECK(st == NM_EMIT_OK, "resolve fmt %u: emit rc=%d [%s]", fmt, static_cast<int>(st), nm_pm4_a8xx_last_error_detail());
        uint32_t averaged = 0, blits = 0;
        for (const auto &r : reg_writes(words)) averaged += (r.first == 0xb2c0u && (r.second & 0x40000u) != 0u);
        for (const Op &op : decode_pkt7(words)) blits += (op.opcode == CP_BLIT);
        const bool srgb = fmt == NM_FMT_BGRA8_UNORM_SRGB;
        CHECK((averaged != 0u) == srgb && (blits != 0u) == srgb, "resolve fmt %u: %u averaging sources, %u CP_BLIT", fmt, averaged, blits);
    }
}

int main(int argc, char **argv) {
    static const char *const kModes[] = {"bsafe-on", "bsafe-off", "on",        "off",          "comp-off",  "lrz-off", "clear-off", "clip-off",
                                         "fsync-on",  "fsync-refused", "fsync-off", "fbd-off", "fbd-all",   "fbd-spm", "fbd-ref", "fbd-reuse", "cost-on", "cost-off",
                                         "first-off", "first-2",    "vsc-on",    "vsc-off", "narrow-on", "narrow-off",
                                         "tail-cost", "tail-lrz-sys", "tail-lrz-gmem", "tail-lrz-off", "prefix-on", "prefix-off", "lrzdir-on", "lrzdir-off", "perfctr-on", "perfctr-off", "dsres-on", "dsres-off",
                                         "ubwc-mip-on", "ubwc-mip-off", "prof-on", "prof-off", "gmemlrz-on",
                                         "gmemlrz-off", "fewdraw-on", "fewdraw-off", "compvsc-on", "compvsc-off", "learn-on", "learn-off",
                                         "hazard-on", "hazard-off", "scoped-on", "scoped-off",
                                         "cleanonly-on", "cleanonly-off", "fastsub-on", "fastsub-off",
                                         "present-on", "present-off", "profext-on", "profext-off",
                                         "ccuguard-on", "ccuguard-off", "genclear-on", "genclear-off",
                                         "binvs-on", "binvs-off", "unmrt-on", "unmrt-off", "b2t", "dsmips",
                                         "copyfmt", "layered", "vstep", "msaa", "blinv", "blinv-change", "blinv-off", "times"};
    bool known = false;
    for (const char *m : kModes) known = known || (argc >= 2 && std::strcmp(argv[1], m) == 0);
    if (argc < 2 || argc > 3 || !known) {
        std::fprintf(stderr,
                     "usage: %s on|off|comp-off|lrz-off|clear-off|clip-off|fsync-on|fsync-refused|fsync-off|fbd-off|"
                     "fbd-all|fbd-spm|fbd-ref|fbd-reuse|cost-on|cost-off|first-off|first-2|vsc-on|vsc-off|narrow-on|narrow-off|"
                     "tail-cost|tail-lrz-sys|tail-lrz-gmem|tail-lrz-off|prefix-on|prefix-off|lrzdir-on|lrzdir-off|perfctr-on|perfctr-off|dsres-on|dsres-off|ubwc-mip-on|ubwc-mip-off|prof-on|prof-off|gmemlrz-on|gmemlrz-off|fewdraw-on|fewdraw-off|compvsc-on|compvsc-off|learn-on|learn-off|hazard-on|hazard-off|scoped-on|scoped-off|cleanonly-on|cleanonly-off|fastsub-on|fastsub-off|present-on|present-off|profext-on|profext-off|ccuguard-on|ccuguard-off|genclear-on|genclear-off|binvs-on|binvs-off|unmrt-on|unmrt-off|bsafe-on|bsafe-off|b2t|dsmips|copyfmt|layered|vstep|msaa|blinv|blinv-change|blinv-off|times [batch-dir]\n",
                     argv[0]);
        return 2;
    }
    if (std::strcmp(argv[1], "cost-on") == 0 || std::strcmp(argv[1], "cost-off") == 0) {
        test_a829_gmem_cost(std::strcmp(argv[1], "cost-on") == 0);
        return g_fail ? 1 : 0;
    }
    if (std::strcmp(argv[1], "fbd-ref") == 0 || std::strcmp(argv[1], "fbd-reuse") == 0) {
        test_fbd_reuse(std::strcmp(argv[1], "fbd-reuse") == 0);
        return g_fail ? 1 : 0;
    }
    // first-off: the caller has set only NATIVE_METAL_A840_SYSMEM_FIRST=0 (every other test
    // as "on", the stream without it); first-2: only NATIVE_METAL_A840_SYSMEM_FIRST=2 (the pass-mode table and the
    // sysmem-first cases only: scissored passes go to sysmem, which the clip / FastSync / clear cases do not model).
    const bool first_off = std::strcmp(argv[1], "first-off") == 0;
    const bool first_2 = std::strcmp(argv[1], "first-2") == 0;
    const uint32_t sf_mode = (first_off || std::strcmp(argv[1], "off") == 0) ? 0u : first_2 ? 2u : 1u;
    if (first_2) {
        test_pass_mode_rules(true, false, sf_mode, nullptr);
        test_sysmem_first(sf_mode);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: A840 sysmem-first first-2: every A840 pass no other rule takes goes to sysmem, scissored "
                    "ones too; fetch passes and the A830 keep GMEM\n");
        return 0;
    }
    // prof-on/prof-off run only the pass-profiler cases (caller arms explicitly
    // in prof-on; the FFI device path arms under NATIVE_METAL_PROFILE_PASSES=1, default off).
    const bool prof_on = std::strcmp(argv[1], "prof-on") == 0;
    const bool prof_off = std::strcmp(argv[1], "prof-off") == 0;
    if (prof_on || prof_off) {
        test_profiler(prof_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: pass profiler %s: %s\n", argv[1],
                    prof_on ? "A840 GMEM/sysmem entries with monotonic CP_ALWAYS_ON_COUNTER slots in stream; A740 unarmed"
                            : "unarmed: no entries, no timestamp writes, streams unchanged");
        return 0;
    }
    if (std::strcmp(argv[1], "times") == 0) {
        test_batch_times();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: times: an armed batch writes the counter first and last and is unchanged between\n");
        return 0;
    }
    // b2t: only the upload-versus-sampler address cases of mipmapped colour textures, in the layout the creation gate
    // selects with the caller's NM_A840_UBWC_MIP (none or =0: linear chain, every case must agree).
    if (std::strcmp(argv[1], "b2t") == 0) {
        test_b2t_upload_vs_sampler();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: b2t: every level-0 upload of a mipmapped colour texture lands where its A840 sampler reads "
                    "(77 sizes and formats, the layout the creation gate selects)\n");
        return 0;
    }
    if (std::strcmp(argv[1], "vstep") == 0) {
        test_vertex_step();
        test_vertex_conversion();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: vstep: a vertex buffer steps per vertex or every n instances, integers convert for float inputs\n");
        return 0;
    }
    if (std::strncmp(argv[1], "blinv", 5) == 0) {
        const uint32_t mode = std::strcmp(argv[1], "blinv-change") == 0 ? 1u : std::strcmp(argv[1], "blinv-off") == 0 ? 0u : 2u;
        test_bindless_invalidate(mode);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: %s: bindless descriptors are invalidated with the registers of each generation\n", argv[1]);
        return 0;
    }
    if (std::strcmp(argv[1], "msaa") == 0) {
        test_sample_positions();
        test_sample_mask();
        test_srgb_tile_resolve();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: msaa: sample positions and sample masks in sysmem and GMEM passes; sRGB tile resolves average linear "
                    "values\n");
        return 0;
    }
    if (std::strcmp(argv[1], "layered") == 0) {
        test_layered();
        test_layered_msaa();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: layered: every layer is cleared and resolved, at the layer distance of the target\n");
        return 0;
    }
    if (std::strcmp(argv[1], "copyfmt") == 0) {
        test_copy_formats();
        test_copy_d24s8_aspects();
        test_clear_d24s8();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: copyfmt: byte-exact copies use formats that keep every bit pattern, D24S8 clears are RGBA8 bytes\n");
        return 0;
    }
    if (std::strcmp(argv[1], "dsmips") == 0) {
        test_ds_mips();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: dsmips: depth/stencil textures with mip levels: Mesa's layout numbers, every level as combined "
                    "and separate stencil attachment at its own addresses and pitches, bad places refused\n");
        return 0;
    }
    // ubwc-mip-on/ubwc-mip-off run only the mipmapped-UBWC cases (caller sets
    // NM_A840_UBWC_MIP=0 for ubwc-mip-off; the layout switch is read once per process).
    const bool ubwc_mip_on = std::strcmp(argv[1], "ubwc-mip-on") == 0;
    const bool ubwc_mip_off = std::strcmp(argv[1], "ubwc-mip-off") == 0;
    if (ubwc_mip_on || ubwc_mip_off) {
        test_ubwc_mip(ubwc_mip_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: mipmapped UBWC %s: %s\n", argv[1],
                    ubwc_mip_on ? "mips=2/3/4 (+11) layouts match Mesa fdl6 per-mip tables incl. <16px "
                                  "linear fallback; A840 descriptors decode to fdl level-0 metrics"
                                : "NM_A840_UBWC_MIP=0: mips>1 UBWC refused exactly as before, mips=1 computes");
        return 0;
    }
    // dsres-on/dsres-off run only the DS-resolve cases (caller sets
    // NM_A840_DSRESOLVE=0 for dsres-off; default on gen8).
    const bool dsres_on = std::strcmp(argv[1], "dsres-on") == 0;
    const bool dsres_off = std::strcmp(argv[1], "dsres-off") == 0;
    if (dsres_on || dsres_off) {
        test_dsresolve(dsres_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: DS resolve %s: %s\n", argv[1],
                    dsres_on ? "A840 sysmem MSAA depth resolve blits sample 0 to the 1x target; A740 rejects"
                             : "NM_A840_DSRESOLVE=0: A840 and A740 both reject");
        return 0;
    }
    // perfctr-on/perfctr-off run only the perf-counter cases (the caller sets
    // NM_A840_PERFCTR=0 for perfctr-off; default on gen8).
    const bool perfctr_on = std::strcmp(argv[1], "perfctr-on") == 0;
    const bool perfctr_off = std::strcmp(argv[1], "perfctr-off") == 0;
    if (perfctr_on || perfctr_off) {
        test_perfctr(perfctr_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: perf counters %s: %s\n", argv[1],
                    perfctr_on ? "A829 reads only the timestamp; A840 reads the full catalogue; A740 rejects"
                               : "NM_A840_PERFCTR=0: A829, A840 and A740 reject the command");
        return 0;
    }
    if (!std::strcmp(argv[1], "tail-cost")) {
        test_tail_cost();
        if (g_fail) return 1;
        std::printf("PASS: A829 terminal bandwidth selection\n");
        return 0;
    }
    if (!std::strcmp(argv[1], "tail-lrz-sys") || !std::strcmp(argv[1], "tail-lrz-gmem") ||
        !std::strcmp(argv[1], "tail-lrz-off")) {
        test_lrz_tail(std::strcmp(argv[1], "tail-lrz-off"), !std::strcmp(argv[1], "tail-lrz-gmem"));
        if (g_fail) return 1;
        std::printf("PASS: A829 %s\n", argv[1]);
        return 0;
    }
    if (!std::strcmp(argv[1], "prefix-on") || !std::strcmp(argv[1], "prefix-off")) {
        test_lrz_prefix(!std::strcmp(argv[1], "prefix-on"));
        if (g_fail) return 1;
        std::printf("PASS: A829 sysmem LRZ %s\n", argv[1]);
        return 0;
    }
    // lrzdir-on/lrzdir-off run only the LRZ direction cases (the caller sets
    // NM_A840_LRZ_DIR=1 for lrzdir-on; read once per process). Default off.
    const bool lrzdir_on = std::strcmp(argv[1], "lrzdir-on") == 0;
    const bool lrzdir_off = std::strcmp(argv[1], "lrzdir-off") == 0;
    if (lrzdir_on || lrzdir_off) {
        test_lrz_dir(lrzdir_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: LRZ direction %s: %s\n", argv[1],
                    lrzdir_on ? "valid A840 sysmem LRZ passes flush with enable+fc+disable_on_wrong_dir "
                                "held (tu_lrz_tiling_end), then reset; direction change still disables"
                              : "pre-existing disable-then-flush end; direction change disables");
        return 0;
    }
    // vsc-on/vsc-off run only the HW VSC case (the caller sets NM_A840_VSC=0 for
    // vsc-off; the switches are read once per process).
    const bool vsc_on = std::strcmp(argv[1], "vsc-on") == 0;
    const bool vsc_off = std::strcmp(argv[1], "vsc-off") == 0;
    if (vsc_on || vsc_off) {
        test_vsc(vsc_on, argc == 3 ? argv[2] : nullptr);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: HW VSC binning %s: %s\n", argv[1],
                    vsc_on ? "A840 GMEM pass bins with the A8XX registers and USE_VISIBILITY draws; "
                             "A740 keeps its HEAD binning"
                           : "NM_A840_VSC=0: A840 pass has no binning and IGNORE_VISIBILITY draws; "
                             "A740 keeps its HEAD binning");
        return 0;
    }
    // narrow-on/narrow-off run only the sysmem-first narrowing case (the caller sets
    // NM_A840_VSC=0 for narrow-off; the switches are read once per process).
    const bool narrow_on = std::strcmp(argv[1], "narrow-on") == 0;
    const bool narrow_off = std::strcmp(argv[1], "narrow-off") == 0;
    if (narrow_on || narrow_off) {
        test_vsc_narrow(narrow_on, argc == 3 ? argv[2] : nullptr);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: gen8 sysmem-first narrowing %s: %s\n", argv[1],
                    narrow_on ? "A840 passes the GMEM stage will bin stay GMEM+VSC with a VSC BO (UBWC "
                                "compositor candidates included); few-draw, small and no-BO "
                                "passes keep sysmem; A740 unchanged"
                              : "NM_A840_VSC=0: every A840 pass keeps the pre-narrowing sysmem-first stream; "
                                "A740 unchanged");
        return 0;
    }
    // gmemlrz-on/gmemlrz-off run only the GMEM+VSC LRZ cases (caller sets NM_A840_GMEM_LRZ=0
    // for gmemlrz-off; the switch is read once per process).
    const bool gmemlrz_on = std::strcmp(argv[1], "gmemlrz-on") == 0;
    const bool gmemlrz_off = std::strcmp(argv[1], "gmemlrz-off") == 0;
    if (gmemlrz_on || gmemlrz_off) {
        test_gmem_lrz(gmemlrz_on, argc == 3 ? argv[2] : nullptr);
        if (gmemlrz_on) test_gmem_lrz_picture();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: GMEM+VSC LRZ %s: %s\n", argv[1],
                    gmemlrz_on ? "A840 multi-tile GMEM depth passes populate LRZ in binning (flush before "
                                 "VSC_BINNING_END), tiles read it, LOAD reuses the kept slot; 1-tile/STENCIL8/"
                                 "fb-fetch/MSAA/LOAD-miss and A740 keep the no-tracker stream; the table never changes "
                                 "a picture (ten fixed passes, 20000 random ones)"
                               : "NM_A840_GMEM_LRZ=0: every case keeps the no-tracker stream byte-identically");
        return 0;
    }
    // compvsc-on/compvsc-off run only the UBWC compositor VSC-exception cases (the caller
    // sets NM_A840_COMPOSITOR_VSC=0 for compvsc-off; read once per process). Default on gen8.
    const bool compvsc_on = std::strcmp(argv[1], "compvsc-on") == 0;
    const bool compvsc_off = std::strcmp(argv[1], "compvsc-off") == 0;
    if (compvsc_on || compvsc_off) {
        test_compositor_vsc(compvsc_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: UBWC compositor VSC exception %s: %s\n", argv[1],
                    compvsc_on ? "A840 VSC-candidate UBWC passes keep GMEM and bin (no compositor take); "
                                 "no-BO and small UBWC passes keep the compositor sysmem take; linear/A740 unchanged"
                               : "NM_A840_COMPOSITOR_VSC=0: every UBWC pass keeps the compositor sysmem take "
                                 "(pre-exception stream); linear/A740 unchanged");
        return 0;
    }
    // learn-on/learn-off run only the cost-model cases (the caller sets
    // NM_A840_AUTOTUNE_LEARN=1 for learn-on; read once per process). Default OFF.
    const bool learn_on = std::strcmp(argv[1], "learn-on") == 0;
    const bool learn_off = std::strcmp(argv[1], "learn-off") == 0;
    if (learn_on || learn_off) {
        test_autotune_learn(learn_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: A840 cost-model demote %s: %s\n", argv[1],
                    learn_on ? "non-binned >=4-draw passes over >=3 active tiles (scissored, and "
                               "fb-fetch on 3..4 tiles) fall back to sysmem when replay x10 > sysmem x11; "
                               "binned (incl. depth), 1..3-draw (fewdraw), <3-tile and A830 passes keep GMEM"
                             : "no NM_A840_AUTOTUNE_LEARN: every case keeps its pre-learn stream "
                               "(few-draw/fb-guard demotes unchanged, learn counter 0)");
        return 0;
    }
    // fewdraw-on/fewdraw-off run only the few-draw demote cases (the caller sets
    // NATIVE_METAL_DISABLE_A840_FEWDRAW_DEMOTE=1 for fewdraw-off; the switch is read once per process).
    const bool fewdraw_on = std::strcmp(argv[1], "fewdraw-on") == 0;
    const bool fewdraw_off = std::strcmp(argv[1], "fewdraw-off") == 0;
    if (fewdraw_on || fewdraw_off) {
        test_fewdraw_demote(fewdraw_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: A840 few-draw GMEM demote %s: %s\n", argv[1],
                    fewdraw_on ? "1..3-draw A840 GMEM passes over >=3 active tiles (scissored, and fb-fetch "
                                 "with <2 barriers) fall back to sysmem; >=4-draw, corner-scissored, small and "
                                 "A830 passes keep GMEM (the 20-draw control bins)"
                               : "NATIVE_METAL_DISABLE_A840_FEWDRAW_DEMOTE=1: every case keeps GMEM");
        return 0;
    }
    // N5: hazard-on/hazard-off run only the hazard SP->SP Fast Path A cases (the caller sets
    // NATIVE_METAL_DISABLE_HAZARD_SP_FAST_SYNC=1 for hazard-off; read once per process).
    const bool hazard_on = std::strcmp(argv[1], "hazard-on") == 0;
    const bool hazard_off = std::strcmp(argv[1], "hazard-off") == 0;
    if (hazard_on || hazard_off) {
        test_hazard_sp_fast_sync(hazard_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: hazard SP->SP fast sync %s: %s\n", argv[1],
                    hazard_on ? "hazard-tracked COMPUTE->COMPUTE (hints=1) takes Fast Path A with dirty "
                                "CCU; untracked (hints=1|32) cleans CCU; UBWC (hints=1|2) never fast"
                              : "NATIVE_METAL_DISABLE_HAZARD_SP_FAST_SYNC=1: hazard case keeps the "
                                "pre-N5 full stream; untracked/UBWC unchanged");
        return 0;
    }
    // Scoped fence: scoped-on/scoped-off run only the stage-scoped MTLFence / scoped
    // event-signal cases (the caller sets NATIVE_METAL_DISABLE_SCOPED_FENCE_SYNC=1 for
    // scoped-off; the switch is read once per process).
    const bool scoped_on = std::strcmp(argv[1], "scoped-on") == 0;
    const bool scoped_off = std::strcmp(argv[1], "scoped-off") == 0;
    if (scoped_on || scoped_off) {
        test_scoped_fence(scoped_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: scoped fence sync %s: %s\n", argv[1],
                    scoped_on ? "A840 scoped COMPUTE fence cleans dirty domains with no CCU "
                                "invalidate; A840 event signal is flush-only; A830 and untagged stay full"
                              : "NATIVE_METAL_DISABLE_SCOPED_FENCE_SYNC=1: full-barrier stream "
                                "unchanged in every case");
        return 0;
    }
    // Cache-clean-only: cleanonly-on/cleanonly-off run only the clean-only barrier cases
    // (the caller sets NATIVE_METAL_DISABLE_CACHE_CLEAN_ONLY=1 for cleanonly-off; the
    // switch is read once per process).
    const bool cleanonly_on = std::strcmp(argv[1], "cleanonly-on") == 0;
    const bool cleanonly_off = std::strcmp(argv[1], "cleanonly-off") == 0;
    if (cleanonly_on || cleanonly_off) {
        test_cache_clean_only(cleanonly_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: cache-clean-only barriers %s: %s\n", argv[1],
                    cleanonly_on ? "A840 writeback-only/indirect barriers emit CACHE_CLEAN with no "
                                   "CACHE_INVALIDATE7; UBWC/texture/CCU-dirty and A830 keep the full flush"
                                 : "NATIVE_METAL_DISABLE_CACHE_CLEAN_ONLY=1: pre-change full-flush "
                                   "stream in every case");
        return 0;
    }
    // Fast submit-end: fastsub-on/fastsub-off run only the final-close cases (the caller sets
    // NATIVE_METAL_DISABLE_FAST_SUBMIT_END=1 for fastsub-off; the switch is read once per
    // process, the kernel-full-epilogue flag is per emit).
    const bool fastsub_on = std::strcmp(argv[1], "fastsub-on") == 0;
    const bool fastsub_off = std::strcmp(argv[1], "fastsub-off") == 0;
    if (fastsub_on || fastsub_off) {
        test_fast_submit_end(fastsub_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: fast submit-end %s: %s\n", argv[1],
                    fastsub_on ? "kernel-flagged A840 final close drops the UCHE CACHE_CLEAN, keeps "
                                 "dirty CCU/blit cleans; pure compute emits no close packets; A830 full"
                               : "NATIVE_METAL_DISABLE_FAST_SUBMIT_END=1: flagged emits byte-identical "
                                 "to unflagged, full final close kept");
        return 0;
    }
    // ccuguard-on / ccuguard-off run only the CCU clean-before-invalidate cases (the caller sets
    // NATIVE_METAL_DISABLE_CCU_GUARD=1 for ccuguard-off; read once per process).
    // genclear-on / genclear-off run only the hardware generic clear cases (the caller sets
    // NATIVE_METAL_GENERIC_CLEAR=1 for genclear-on; read once per process). [batch-dir] receives the case batches.
    const bool genclear_on = std::strcmp(argv[1], "genclear-on") == 0;
    if (genclear_on || std::strcmp(argv[1], "genclear-off") == 0) {
        test_generic_clear(genclear_on, argc == 3 ? argv[2] : nullptr);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: A840 sysmem hardware generic clear %s\n", argv[1]);
        return 0;
    }
    // binvs-on / binvs-off run only the binning-pass pipeline state cases (the caller sets
    // NATIVE_METAL_BINVS_STRIP=1 for binvs-on; read once per process).
    const bool binvs_on = std::strcmp(argv[1], "binvs-on") == 0;
    if (binvs_on || std::strcmp(argv[1], "binvs-off") == 0) {
        test_binvs(binvs_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: A840 binning-pass pipeline state %s: %s\n", argv[1],
                    binvs_on ? "binning segment = Turnip VS_BINNING register set (+ kept rasterizer regs), values "
                               "equal to the full SDS; the binning pass binds it (or the inline form), tiles keep "
                               "the full state"
                             : "segment refused, inline_args[4] ignored, stream identical, counters unchanged");
        return 0;
    }
    // unmrt-on / unmrt-off run only the nil-colour-attachment cases (the caller sets NATIVE_METAL_UNBOUND_MRT=0
    // for unmrt-off; read once per process).
    const bool unmrt_on = std::strcmp(argv[1], "unmrt-on") == 0;
    if (unmrt_on || std::strcmp(argv[1], "unmrt-off") == 0) {
        test_unbound_mrt(unmrt_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: pipeline colour outputs the pass leaves nil %s: %s\n", argv[1],
                    unmrt_on ? "emitted as no-format inline state, the pre-baked SDS skipped, counters count the binds"
                             : "old stream, output masks stay on, counters unchanged");
        return 0;
    }
    // bsafe-on / bsafe-off (the caller sets NATIVE_METAL_BINDLESS_SAFE=1 for bsafe-on; read once per process).
    const bool bsafe_on = std::strcmp(argv[1], "bsafe-on") == 0;
    if (bsafe_on || std::strcmp(argv[1], "bsafe-off") == 0) {
        test_bindless_safe(bsafe_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: bindless safety %s: legal empty texture descriptors, stats report the word, a pass without an IB1 split is unchanged\n",
                    argv[1]);
        return 0;
    }
    const bool ccuguard_on = std::strcmp(argv[1], "ccuguard-on") == 0;
    const bool ccuguard_off = std::strcmp(argv[1], "ccuguard-off") == 0;
    if (ccuguard_on || ccuguard_off) {
        test_ccu_guard(ccuguard_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: CCU clean-before-invalidate %s\n", argv[1]);
        return 0;
    }
    // present-on / present-off run only the present-only batch cases (the caller sets
    // NATIVE_METAL_DISABLE_PRESENT_SHORT=1 for present-off; read once per process).
    const bool present_on = std::strcmp(argv[1], "present-on") == 0;
    const bool present_off = std::strcmp(argv[1], "present-off") == 0;
    if (present_on || present_off) {
        test_present_short(present_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: short present-only IB %s: %s\n", argv[1],
                    present_on ? "A840 present-only batch keeps invalidations + WFI + BR, drops the static init; "
                                 "A740 and present+barrier keep the full preamble"
                               : "NATIVE_METAL_DISABLE_PRESENT_SHORT=1: full preamble everywhere");
        return 0;
    }
    // profext-on / profext-off run only the profiler blit-entry case (the caller sets
    // NATIVE_METAL_PROFILE_PASSES_EXT=1 for profext-on; read once per process).
    const bool profext_on = std::strcmp(argv[1], "profext-on") == 0;
    const bool profext_off = std::strcmp(argv[1], "profext-off") == 0;
    if (profext_on || profext_off) {
        test_profiler_ext(profext_on);
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        std::printf("PASS: pass profiler ext %s: %s\n", argv[1],
                    profext_on ? "armed A840 blit gets its own kind-4 entry and timestamp pair"
                               : "no switch: no blit entry, only the batch timestamps (stream before W12)");
        return 0;
    }
    const bool comp_off = std::strcmp(argv[1], "comp-off") == 0;
    const bool lrz_off = std::strcmp(argv[1], "lrz-off") == 0;
    const bool clear_off = std::strcmp(argv[1], "clear-off") == 0;
    const bool clip_off = std::strcmp(argv[1], "clip-off") == 0;
    const bool fsync_on = std::strcmp(argv[1], "fsync-on") == 0;
    const bool fsync_refused = std::strcmp(argv[1], "fsync-refused") == 0;
    const bool fsync_off = std::strcmp(argv[1], "fsync-off") == 0;
    const bool fbd_off = std::strcmp(argv[1], "fbd-off") == 0;
    const bool fbd_all = std::strcmp(argv[1], "fbd-all") == 0;
    const bool fbd_spm = std::strcmp(argv[1], "fbd-spm") == 0;
    const bool on = std::strcmp(argv[1], "on") == 0 || lrz_off || clear_off || clip_off || fsync_on || fsync_refused ||
                    fsync_off || fbd_off || fbd_all || fbd_spm || first_off;
    // FastSync is built in; "off" (NATIVE_METAL_DISABLE_FAST_SYNC=1 among the off switches),
    // fsync-refused and fsync-off set the off switch.
    const bool fsync = !(std::strcmp(argv[1], "off") == 0 || fsync_refused || fsync_off);
    (void)fsync_on;
    test_pass_mode_rules(on, comp_off, sf_mode, argc == 3 ? argv[2] : nullptr);
    test_sysmem_first(sf_mode);
    test_fast_sync(fsync);
    test_stencil_state();
    test_packed_msaa_clear();
    test_lrz((on || comp_off) && !lrz_off);
    test_clear_area(on || comp_off, (on || comp_off) && !clear_off);
    test_gmem_scissor_clip((on || comp_off) && !clip_off);
    const uint32_t fbd_mode = fbd_off ? 0u : fbd_all ? 2u : 1u;
    test_fb_fetch_drain(fbd_mode, fbd_spm);
    if (g_fail) {
        std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: Gen8 stencil state on both routes and A830 packed 2x/4x depth/stencil clears\n");
    std::printf("PASS: A840 framebuffer-fetch drain %s: %s%s\n", argv[1],
                fbd_mode == 0u   ? "no draw is drained (NATIVE_METAL_FB_FETCH_DRAIN=0, the stream without it)"
                : fbd_mode == 2u ? "every draw of an A840 sysmem pass with a reading pipeline is drained"
                                 : "each A840 sysmem draw of a reading pipeline is drained, no other",
                fbd_spm ? "; sysmem feedback passes use FLUSH_PER_OVERLAP"
                        : "; GMEM passes, plain passes and the A830 never; FLUSH_PER_OVERLAP_AND_OVERWRITE kept");
    std::printf("PASS: A840 sysmem-first %s: %s\n", argv[1],
                sf_mode == 1u ? "unscissored A840 passes no other rule takes go to sysmem (large, depth, 5-draw), "
                                "scissored ones keep GMEM and are counted unless few-draw over >=3 tiles "
                                "(few-draw demote); fetch passes and the A830 keep GMEM"
                              : "off: no pass is taken by it (NATIVE_METAL_A840_SYSMEM_FIRST=0, the stream without it)");
    std::printf("PASS: GMEM scissor clip %s: %s\n", argv[1],
                ((on || comp_off) && !clip_off) ? "a corner-scissored A840 GMEM pass replays fewer tiles"
                                                : "every GMEM pass replays every tile");
    std::printf("PASS: A840 sysmem clear extent %s: %s\n", argv[1],
                ((on || comp_off) && !clear_off)
                    ? "A840 sysmem passes clear the render area only (pass_fusion_matrix model: 0 wrong, 0 halo); "
                      "the A830 and the A740 clear the whole target"
                    : "every sysmem pass clears the whole target (the upstream stream)");
    std::printf("PASS: A840 pass-mode rules %s: %s; FastSync: %s; LRZ: %s\n", argv[1],
                on ? "unscissored UBWC colour passes go to sysmem by the compositor rule, unscissored small few-draw "
                     "passes by the small-pass rule, both counted; the other unscissored A840 passes by sysmem-first "
                     "unless it is off; scissored passes keep GMEM unless few-draw over >=3 tiles (few-draw "
                     "demote); A830 and A740 passes keep GMEM"
                   : comp_off ? "no pass is taken by the compositor rule; unscissored small few-draw passes (UBWC "
                                "too) go to sysmem; scissored passes keep GMEM"
                              : "no pass is taken by an A840 rule",
                fsync ? "A840 barriers wait once, A830 barriers twice (built in)"
                      : "every barrier waits twice (NATIVE_METAL_DISABLE_FAST_SYNC=1)",
                ((on || comp_off) && !lrz_off)
                    ? "A840 sysmem depth passes run with LRZ in the 3-slice layout and are counted, a loaded depth "
                      "target reuses its slot; the A830, colour-only passes and targets too large for a slot do not"
                    : "no stream differs from the one without LRZ config");
    return 0;
}
