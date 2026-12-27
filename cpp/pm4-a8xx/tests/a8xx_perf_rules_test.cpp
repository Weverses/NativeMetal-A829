// SPDX-License-Identifier: MIT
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
// Both rules take only a pass that sets no viewport or scissor (iceland 0033, upstream's rule: every early sysmem
// rule requires !has_scissor_cmd). A scissored pass (a partial repaint: small, UBWC or both) keeps GMEM in every
// mode, where the scissor-union clip limits its tile work. The other cases set no viewport or scissor.
//
// FastSync (built in since iceland 0046, as upstream runs it since its pull request 69): an A840 barrier emits its
// cleans and invalidates back to back and waits once (the UCHE invalidate is followed by CP_WAIT_MEM_WRITES; no CCU
// invalidate follows a wait). The A830 on the same instance, and the A840 with NATIVE_METAL_DISABLE_FAST_SYNC=1
// (also when NATIVE_METAL_ENABLE_FAST_SYNC=1, 0035's opt-in, is set), emit the two-wait sequence (clean, wait,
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
// Sysmem clear extent (iceland 0030): on the A840 the A2D clears of a sysmem pass cover its render area, not the
// whole target, so a 31 x 29 pass into 64 x 64 targets (nm-gpubench pass_fusion_matrix) leaves the pixels outside
// the render area alone; the pass_fusion_matrix count is modelled from the emitted clear rectangle and draw window.
// The A830 and the A740 keep the whole-target clear. NATIVE_METAL_DISABLE_A840_SYSMEM_CLEAR_AREA=1 turns it off.
// Scissored passes asked for in sysmem (WindowServer's every pass on the A840 since iceland 0045), linear or UBWC, with
// or without depth, clear the render area too.
//
// GMEM scissor clip (upstream code; iceland 0034): a GMEM pass scissored to a corner replays only the tiles that
// touch the scissor on the A840. NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP=1 turns the clip off.
//
// Sysmem-first (iceland 0041): an A840 1x pass the planner asked for in GMEM that neither rule above takes, without
// framebuffer fetch, transient colour or memoryless depth, goes to sysmem when it sets no viewport or scissor (mode
// 1, built in), scissored ones too with NATIVE_METAL_A840_SYSMEM_FIRST=2; =0 is the stream before 0041. Counted by
// nm_pm4_a8xx_get_a840_sysmem_first (passes, and scissored passes it left in GMEM in mode 1).
//
// usage: a8xx_perf_rules_test on|off|comp-off|lrz-off|clear-off|clip-off|fsync-on|fsync-refused|fsync-off|fbd-off|fbd-all
//        |fbd-spm|first-off|first-2 [batch-dir]
//   first-off the caller has set only NATIVE_METAL_A840_SYSMEM_FIRST=0; first-2 only NATIVE_METAL_A840_SYSMEM_FIRST=2
//   (off: the caller has also set NATIVE_METAL_A840_SYSMEM_FIRST=0)
//   batch-dir: the A840 UBWC cases' batches are also written there (<case>.batch), for pm4_batch_to_rd and cffdump
//   on        built-in defaults (no switch in the environment)
//   comp-off  the caller has set only NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM=1
//   lrz-off   the caller has set only NATIVE_METAL_DISABLE_LRZ=1
//   clear-off the caller has set only NATIVE_METAL_DISABLE_A840_SYSMEM_CLEAR_AREA=1
//   clip-off  the caller has set only NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP=1
//   fsync-on  the caller has set only NATIVE_METAL_ENABLE_FAST_SYNC=1 (no effect since 0046: A840 barriers wait once)
//   fsync-refused  the caller has set NATIVE_METAL_ENABLE_FAST_SYNC=1 and NATIVE_METAL_DISABLE_FAST_SYNC=1 (two waits)
//   fsync-off the caller has set only NATIVE_METAL_DISABLE_FAST_SYNC=1 (0046's off switch: two waits)
//   off  the caller has set the six off switches; every pass must keep GMEM, every barrier the two-wait sequence,
//        no pass has LRZ, a sysmem pass asked by the planner clears the whole target, every GMEM tile is replayed
//   fbd-off   the caller has set only NATIVE_METAL_FB_FETCH_DRAIN=0
//   fbd-all   the caller has set only NATIVE_METAL_FB_FETCH_DRAIN=2
//   fbd-spm   the caller has set only NATIVE_METAL_FB_FETCH_SPM=1
// The switches are read once per process, so the states are separate runs.
//
// Framebuffer-fetch drain (iceland 0038; lenzhang/UniXNU-xiaomipad8pro Turnip patch 0007, MIT): in an A840 sysmem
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
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/mesa_a740_regs.hpp"  // packet and event numbers (adreno_pm4.xml.h)
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a740/ubwc_a740.h"
#include "pm4_a8xx/pm4_a8xx_cabi.h"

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
    std::memcpy(out.data() + hdr.commands_offset, cmds.data(), hdr.commands_bytes);
    std::memcpy(out.data() + hdr.resources_offset, ress.data(), hdr.resources_bytes);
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
    bool stencil_test = false;
    uint32_t samples = 1;
    bool stencil_load = false;
};

// BEGIN_PASS, BIND_RENDER_PIPELINE, SET_VIEWPORT_SCISSOR (only with `scissor`: viewport w x h, scissor `sc` or, when
// `sc` is null, w x h at 0,0), with a depth target SET_DEPTH_STENCIL_STATE, `draws` x DRAW (triangle strip, 4
// vertices), END_PASS. Without `scissor` the pass sets no viewport or scissor (Metal's defaults: the render area).
struct ScissorRect {
    uint32_t x, y, w, h;
};
std::vector<uint8_t> make_batch(const Pass &k, bool scissor = true, const ScissorRect *sc = nullptr) {
    Pipe p = blend_pipe();
    p.pl.sample_count = k.samples;
    if (k.depth) { // opaque: a blending draw that writes depth turns LRZ write off for the pass
        p.pl.blend_enable = 0;
        p.mrt.mrts[0].blend_enable = 0;
    }
    const uint32_t tw = k.tw ? k.tw : k.w, th = k.th ? k.th : k.h;
    uint32_t stride = tw * 4u * k.samples;
    uint64_t color_bytes = static_cast<uint64_t>(stride) * th;
    uint64_t layer_bytes = color_bytes;
    if (k.ubwc) {
        NmA740Ubwc4Layout u{};
        CHECK(nm_a740_compute_ubwc4_layout(tw, th, NM_FMT_BGRA8_UNORM, k.samples, 1, 1, &u) == NM_EMIT_OK, "UBWC layout");
        stride = u.pixel_pitch;
        color_bytes = u.total_bo_bytes;
        layer_bytes = u.pixel_layer_size;
    }
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, kColorVa, color_bytes, NM_FMT_BGRA8_UNORM, tw, th, stride),
    };
    if (k.ubwc) {
        ress[0].layout = NM_LAYOUT_UBWC_4;
        ress[0].visibility.capability_flags |= NM_VIS_UBWC_APPROVED_BY_BACKEND;
    }
    NmA740Tiled63Layout dl{};
    NmA740Ubwc4Layout du{};
    const uint16_t depth_fmt = static_cast<uint16_t>(k.depth_fmt);
    if (k.depth) {
        if (k.depth_ubwc) {
            CHECK(nm_a740_compute_ubwc4_layout(tw, th, depth_fmt, k.samples, 1, 1, &du) == NM_EMIT_OK, "UBWC depth layout");
            ress.push_back(make_res(4, NM_RES_TEXTURE_2D, kDepthVa, du.total_bo_bytes, depth_fmt, tw, th,
                                    du.pixel_pitch));
            ress.back().layout = NM_LAYOUT_UBWC_4;
            ress.back().visibility.capability_flags |= NM_VIS_UBWC_APPROVED_BY_BACKEND;
        } else {
            CHECK(nm_a740_compute_tiled63_layout(tw, th, depth_fmt, k.samples, 1, &dl) == NM_EMIT_OK, "depth layout");
            ress.push_back(make_res(4, NM_RES_TEXTURE_2D, kDepthVa, dl.total_bo_bytes, depth_fmt, tw, th,
                                    dl.pixel_pitch));
            ress.back().layout = NM_LAYOUT_TILED_6_3;
        }
    }
    const uint32_t vs_res = static_cast<uint32_t>(ress.size());
    ress.push_back(make_res(2, NM_RES_SHADER_BINARY, kVsVa, 4096));
    ress.push_back(make_res(3, NM_RES_SHADER_BINARY, kFsVa, 4096));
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
    rp.colors[0].sample_count = k.samples;
    rp.render_width = k.w;
    rp.render_height = k.h;
    rp.colors[0].va = kColorVa;
    rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
    rp.colors[0].width = tw;
    rp.colors[0].height = th;
    rp.colors[0].stride_bytes = stride;
    rp.colors[0].array_pitch_bytes = layer_bytes;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].layout = k.ubwc ? NM_LAYOUT_UBWC_4 : NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = k.load;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    // A transient colour attachment prevents the A830 sysmem-first rule from rerouting this case.
    if (k.stencil_test && k.mode == NM_RENDER_MODE_GMEM) rp.colors[0].store_action = NM_STORE_ACTION_DONT_CARE;
    if (k.depth) {
        rp.has_depth_stencil = 1;
        rp.depth_stencil.sample_count = k.samples;
        rp.depth_stencil.va = kDepthVa;
        rp.depth_stencil.size_bytes = k.depth_ubwc ? du.total_bo_bytes : dl.total_bo_bytes;
        rp.depth_stencil.width = tw;
        rp.depth_stencil.height = th;
        rp.depth_stencil.stride_bytes = k.depth_ubwc ? du.pixel_pitch : dl.pixel_pitch;
        rp.depth_stencil.array_pitch_bytes = k.depth_ubwc ? du.pixel_layer_size : dl.layer_size;
        rp.depth_stencil.pixel_format = depth_fmt;
        rp.depth_stencil.layout = k.depth_ubwc ? NM_LAYOUT_UBWC_4 : NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = k.depth_load ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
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

    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BEGIN_PASS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 0;
        c.resource_count = k.depth ? 2 : 1;
        c.payload_offset = rp_off;
        c.payload_bytes = sizeof(rp);
        c.inline_args[0] = 1;
        c.inline_args[1] = 1;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{0, 0, 0, kColorVa, 2, 0});
        if (k.depth) rels.push_back(NmRelocEntry{0, 1, 0, kDepthVa, 2, 0});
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
    for (uint32_t d = 0; d < k.draws; ++d) {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DRAW_PRIMITIVES;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.inline_args[0] = NM_PRIM_TRIANGLE_STRIP;
        c.inline_args[1] = 0ULL | (4ULL << 32);
        c.inline_args[2] = 1ULL;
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
    uint32_t bytes;
    NmPm4LrzTracker tracker{};
    explicit LrzScratch(uint32_t scratch_bytes) : bytes(scratch_bytes) {
        tracker.slot_bytes = (bytes / NM_PM4_LRZ_MAX_SLOTS) & ~0xFFFu;
        for (uint32_t i = 0; i < NM_PM4_LRZ_MAX_SLOTS; ++i) {
            tracker.slots[i].lrz_buf_va = kLrzVa + static_cast<uint64_t>(i) * tracker.slot_bytes;
        }
    }
};

// Emits one batch on the instance of `chip`; the IB1 words are copied out before the borrowed result is released.
NmEmitStatus emit(uint32_t chip, bool gen8, const std::vector<uint8_t> &b, std::vector<uint32_t> *words,
                  LrzScratch *lrz = nullptr) {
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
// mode of this run (iceland 0041: 1 built in, 0 with NATIVE_METAL_A840_SYSMEM_FIRST=0 or in "off", 2 with =2): an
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
        {"A830 256x256 1 draw load", kA830, true, {NM_RENDER_MODE_GMEM, 256, 256, 1, NM_LOAD_ACTION_LOAD}, true},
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
    };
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
        const bool fast = on && (k.chip == kA840 || k.chip == kA830);
        CHECK(fast ? (one_wait >= 1u && two_wait == 0u && counted >= 1u)
                   : (one_wait == 0u && two_wait >= 1u && counted == 0u),
              "%s: one-wait barriers=%u two-wait barriers=%u counted=%llu, want %s", k.name, one_wait, two_wait,
              static_cast<unsigned long long>(counted), fast ? "FastSync" : "the two-wait sequence");
        std::printf("%-28s words=%u wait_for_idle=%u one-wait=%u two-wait=%u a840_fsync=%llu\n", k.name,
                    static_cast<unsigned>(words.size()), wfi, one_wait, two_wait,
                    static_cast<unsigned long long>(counted));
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
    for (uint32_t chip : {NM_ADRENO830_CHIP_ID, NM_ADRENO830_CHIP_ID_KGSL, NM_ADRENO840_CHIP_ID}) {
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

void test_msaa_depth_stencil_resolve() {
    constexpr uint64_t kResDepthVa = 0x50000000ULL;
    constexpr uint64_t kResStencilVa = 0x52000000ULL;

    auto make_ds_resolve_batch = [&](uint32_t mode, uint32_t w, uint32_t h, uint32_t tw, uint32_t th,
                                     uint32_t samples, uint16_t ds_fmt, uint32_t depth_store, uint32_t stencil_store,
                                     bool has_res_depth, bool has_res_stencil,
                                     const ScissorRect *sc = nullptr) -> std::vector<uint8_t> {
        Pipe p = blend_pipe();
        p.pl.sample_count = samples;
        p.pl.blend_enable = 0;
        p.mrt.mrts[0].blend_enable = 0;

        NmA740Tiled63Layout cl{};
        CHECK(nm_a740_compute_tiled63_layout(tw, th, NM_FMT_BGRA8_UNORM, samples, 1, &cl) == NM_EMIT_OK, "color layout");
        NmA740Tiled63Layout dl{};
        CHECK(nm_a740_compute_tiled63_layout(tw, th, ds_fmt, samples, 1, &dl) == NM_EMIT_OK, "ds msaa layout");
        NmA740Tiled63Layout rdl{};
        CHECK(nm_a740_compute_tiled63_layout(tw, th, ds_fmt, 1, 1, &rdl) == NM_EMIT_OK, "ds 1x resolve layout");

        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_TEXTURE_2D, kColorVa, cl.total_bo_bytes, NM_FMT_BGRA8_UNORM, tw, th, cl.pixel_pitch),
            make_res(4, NM_RES_TEXTURE_2D, kDepthVa, dl.total_bo_bytes, ds_fmt, tw, th, dl.pixel_pitch),
        };
        ress[0].layout = NM_LAYOUT_TILED_6_3;
        ress[1].layout = NM_LAYOUT_TILED_6_3;
        uint32_t pass_res_count = 2;
        if (has_res_depth) {
            ress.push_back(make_res(5, NM_RES_TEXTURE_2D, kResDepthVa, rdl.total_bo_bytes, ds_fmt, tw, th, rdl.pixel_pitch));
            ress.back().layout = NM_LAYOUT_TILED_6_3;
            ++pass_res_count;
        }
        if (has_res_stencil) {
            ress.push_back(make_res(6, NM_RES_TEXTURE_2D, kResStencilVa, rdl.total_bo_bytes, ds_fmt, tw, th, rdl.pixel_pitch));
            ress.back().layout = NM_LAYOUT_TILED_6_3;
            ++pass_res_count;
        }
        const uint32_t vs_res = static_cast<uint32_t>(ress.size());
        ress.push_back(make_res(2, NM_RES_SHADER_BINARY, kVsVa, 4096));
        ress.push_back(make_res(3, NM_RES_SHADER_BINARY, kFsVa, 4096));

        std::vector<uint8_t> payload;
        auto push = [&](const void *v, size_t n) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(payload.size());
            payload.resize(off + n);
            std::memcpy(payload.data() + off, v, n);
            return off;
        };

        NmRenderPassBeginPayload rp{};
        rp.render_mode = mode;
        rp.color_count = 1;
        rp.sample_count = samples;
        rp.render_width = w;
        rp.render_height = h;
        rp.colors[0].va = kColorVa;
        rp.colors[0].size_bytes = cl.total_bo_bytes;
        rp.colors[0].width = tw;
        rp.colors[0].height = th;
        rp.colors[0].stride_bytes = cl.pixel_pitch;
        rp.colors[0].array_pitch_bytes = cl.layer_size;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_TILED_6_3;
        rp.colors[0].sample_count = samples;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_DONT_CARE;

        rp.has_depth_stencil = 1;
        rp.depth_stencil.va = kDepthVa;
        rp.depth_stencil.size_bytes = dl.total_bo_bytes;
        rp.depth_stencil.width = tw;
        rp.depth_stencil.height = th;
        rp.depth_stencil.stride_bytes = dl.pixel_pitch;
        rp.depth_stencil.array_pitch_bytes = dl.layer_size;
        rp.depth_stencil.pixel_format = ds_fmt;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.sample_count = samples;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = depth_store;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;
        rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS
            | ((static_cast<uint32_t>(NM_LOAD_ACTION_CLEAR) & NM_ATT_FLAG_STENCIL_LOAD_MASK) << NM_ATT_FLAG_STENCIL_LOAD_SHIFT)
            | ((stencil_store & NM_ATT_FLAG_STENCIL_STORE_MASK) << NM_ATT_FLAG_STENCIL_STORE_SHIFT)
            | (has_res_depth ? NM_ATT_FLAG_HAS_RESOLVE_TARGET : 0u)
            | (has_res_stencil ? NM_ATT_FLAG_HAS_STENCIL_RESOLVE_TARGET : 0u);
        rp.stencil_clear_value = 0x5Au;

        const uint32_t rp_off = push(&rp, sizeof(rp));
        auto make_res_att = [&](uint64_t va) {
            NmRenderPassAttachmentDesc a{};
            a.va = va;
            a.size_bytes = rdl.total_bo_bytes;
            a.width = tw;
            a.height = th;
            a.stride_bytes = rdl.pixel_pitch;
            a.array_pitch_bytes = rdl.layer_size;
            a.pixel_format = ds_fmt;
            a.layout = NM_LAYOUT_TILED_6_3;
            a.sample_count = 1;
            a.load_action = NM_LOAD_ACTION_DONT_CARE;
            a.store_action = NM_STORE_ACTION_STORE;
            return a;
        };
        if (has_res_depth) {
            const auto rd = make_res_att(kResDepthVa);
            push(&rd, sizeof(rd));
        }
        if (has_res_stencil) {
            const auto rs = make_res_att(kResStencilVa);
            push(&rs, sizeof(rs));
        }
        const uint32_t rp_bytes = static_cast<uint32_t>(payload.size()) - rp_off;

        const uint32_t pipe_off = push(&p.pl, sizeof(p.pl));
        push(&p.mrt, sizeof(p.mrt));
        push(&p.link, sizeof(p.link));
        push(&p.ext2, sizeof(p.ext2));
        const uint32_t pipe_bytes = static_cast<uint32_t>(payload.size()) - pipe_off;

        NmViewportScissorPayload vp{};
        vp.width = static_cast<float>(w);
        vp.height = static_cast<float>(h);
        vp.zfar = 1.0f;
        vp.scissor_x = sc ? sc->x : 0u;
        vp.scissor_y = sc ? sc->y : 0u;
        vp.scissor_w = sc ? sc->w : w;
        vp.scissor_h = sc ? sc->h : h;
        vp.viewport_count = 1;
        vp.guardband_horz = 511;
        vp.guardband_vert = 511;
        const uint32_t vp_off = push(&vp, sizeof(vp));

        NmDepthStencilPayload dss{};
        dss.depth_test_enable = 1;
        dss.depth_write_enable = 1;
        dss.depth_compare_func = NM_COMPARE_LESS;
        dss.stencil_enable = 1;
        dss.stencil_front_word = (1u << 16) | NM_COMPARE_EQUAL | (2u << 8);
        dss.stencil_back_word = dss.stencil_front_word;
        dss.stencil_read_write_mask = 0xFFFFFFFFu;
        dss.stencil_ref = 0x5A5Au;
        const uint32_t dss_off = push(&dss, sizeof(dss));

        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BEGIN_PASS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 0;
            c.resource_count = pass_res_count;
            c.payload_offset = rp_off;
            c.payload_bytes = rp_bytes;
            c.inline_args[0] = 1;
            c.inline_args[1] = 1;
            cmds.push_back(c);
            rels.push_back(NmRelocEntry{0, 0, 0, kColorVa, 2, 0});
            rels.push_back(NmRelocEntry{0, 1, 0, kDepthVa, 2, 0});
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
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.payload_offset = vp_off;
            c.payload_bytes = sizeof(vp);
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.payload_offset = dss_off;
            c.payload_bytes = sizeof(dss);
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_PRIMITIVES;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.inline_args[0] = NM_PRIM_TRIANGLE_STRIP;
            c.inline_args[1] = 0ULL | (4ULL << 32);
            c.inline_args[2] = 1ULL;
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
        return build_batch(cmds, ress, rels, payload);
    };

    const auto op_store_d = A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_STORE, .sample_0 = true, .depth = true, .buffer_id = 8);
    const auto op_store_s = A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_STORE, .sample_0 = true, .depth = true, .buffer_id = 9);

    // 1. QQ/ANGLE case on A830 GMEM: 4x D32S8, depth=DontCare, stencil=MultisampleResolve.
    {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const auto batch = make_ds_resolve_batch(
            NM_RENDER_MODE_GMEM, 128, 128, 128, 128, 4, NM_FMT_DEPTH32_FLOAT_STENCIL8,
            NM_STORE_ACTION_DONT_CARE, NM_STORE_ACTION_MULTISAMPLE_RESOLVE, false, true);
        const NmEmitStatus st = emit(NM_ADRENO830_CHIP_ID, true, batch, &words);
        CHECK(st == NM_EMIT_OK, "A830 GMEM 4x D32S8 stencil resolve failed rc=%d [%s]", int(st), nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        CHECK(ps.gmem_emitted == 1u && ps.sysmem_emitted == 0u,
              "A830 GMEM 4x D32S8 stencil resolve should stay in GMEM (gmem=%llu sysmem=%llu)",
              (unsigned long long)ps.gmem_emitted, (unsigned long long)ps.sysmem_emitted);
        unsigned store_s_cnt = 0, store_d_cnt = 0;
        for (const auto &[reg, val] : reg_writes(words)) {
            if (reg == op_store_s.reg && val == op_store_s.value) ++store_s_cnt;
            if (reg == op_store_d.reg && val == op_store_d.value) ++store_d_cnt;
        }
        CHECK(store_s_cnt >= 1u && store_d_cnt == 0u,
              "A830 GMEM stencil-only resolve expected buffer_id=9 store>=1 and buffer_id=8 store==0, got s=%u d=%u",
              store_s_cnt, store_d_cnt);
    }

    // 2. A830 GMEM 4x D32S8 StoreAndMultisampleResolve on BOTH depth and stencil -> Group 1 + CCU_END_RESOLVE_GROUP + Group 2.
    {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const auto batch = make_ds_resolve_batch(
            NM_RENDER_MODE_GMEM, 128, 128, 128, 128, 4, NM_FMT_DEPTH32_FLOAT_STENCIL8,
            NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE, NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE, true, true);
        const NmEmitStatus st = emit(NM_ADRENO830_CHIP_ID, true, batch, &words);
        CHECK(st == NM_EMIT_OK, "A830 GMEM StoreAndMultisampleResolve failed rc=%d [%s]", int(st), nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        CHECK(ps.gmem_emitted == 1u && ps.sysmem_emitted == 0u, "StoreAndMultisampleResolve should use GMEM");
        unsigned store_d_cnt = 0, store_s_cnt = 0, end_group_cnt = 0;
        for (const auto &[reg, val] : reg_writes(words)) {
            if (reg == op_store_d.reg && val == op_store_d.value) ++store_d_cnt;
            if (reg == op_store_s.reg && val == op_store_s.value) ++store_s_cnt;
        }
        for (const Op &op : decode_pkt7(words)) {
            if (op.opcode == CP_EVENT_WRITE7 && op.event == CCU_END_RESOLVE_GROUP) ++end_group_cnt;
        }
        CHECK(store_d_cnt >= 2u && store_s_cnt >= 2u && end_group_cnt >= 2u,
              "StoreAndMultisampleResolve expected >=2 depth stores, >=2 stencil stores, >=2 CCU_END_RESOLVE_GROUP, got d=%u s=%u g=%u",
              store_d_cnt, store_s_cnt, end_group_cnt);
    }

    // 3. A830 SYSMEM forced 4x D32S8 combined depth+stencil resolve -> emits A2D RM6_BLIT2DSCALE blits with Sample0.
    {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const auto batch = make_ds_resolve_batch(
            NM_RENDER_MODE_SYSMEM, 128, 128, 128, 128, 4, NM_FMT_DEPTH32_FLOAT_STENCIL8,
            NM_STORE_ACTION_MULTISAMPLE_RESOLVE, NM_STORE_ACTION_MULTISAMPLE_RESOLVE, true, true);
        const NmEmitStatus st = emit(NM_ADRENO830_CHIP_ID, true, batch, &words);
        CHECK(st == NM_EMIT_OK, "A830 SYSMEM 4x D32S8 depth+stencil resolve failed rc=%d [%s]", int(st), nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        CHECK(ps.sysmem_emitted == 1u && ps.gmem_emitted == 0u, "SYSMEM DS resolve must emit SYSMEM");
        bool saw_res_depth_va = false, saw_res_stencil_va = false;
        NmA740Tiled63Layout rdl{}, stl{};
        uint64_t st_off = 0;
        CHECK(nm_a740_compute_tiled63_layout(128, 128, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 1, &rdl) == NM_EMIT_OK, "rdl");
        CHECK(nm_a740_compute_d32s8_stencil_plane(128, 128, rdl.pixel_pitch, 1, &st_off, &stl) == NM_EMIT_OK, "stl");
        const uint64_t expected_stencil_va = kResStencilVa + st_off;
        for (const auto &[reg, val] : reg_writes(words)) {
            if (val == static_cast<uint32_t>(kResDepthVa)) saw_res_depth_va = true;
            if (val == static_cast<uint32_t>(expected_stencil_va)) saw_res_stencil_va = true;
        }
        CHECK(saw_res_depth_va && saw_res_stencil_va,
              "SYSMEM DS resolve must program both depth resolve VA and D32S8 stencil plane resolve VA (d=%d s=%d)",
              int(saw_res_depth_va), int(saw_res_stencil_va));
    }

    // 4. Unaligned partial-rect (300x150 into 320x160) 4x D32S8 resolve asked for GMEM -> must fall back to SYSMEM.
    {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const auto batch = make_ds_resolve_batch(
            NM_RENDER_MODE_GMEM, 300, 150, 320, 160, 4, NM_FMT_DEPTH32_FLOAT_STENCIL8,
            NM_STORE_ACTION_DONT_CARE, NM_STORE_ACTION_MULTISAMPLE_RESOLVE, false, true);
        const NmEmitStatus st = emit(NM_ADRENO830_CHIP_ID, true, batch, &words);
        CHECK(st == NM_EMIT_OK, "A830 partial-rect DS resolve fallback failed rc=%d [%s]", int(st), nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        CHECK(ps.gmem_emitted == 0u && ps.sysmem_emitted == 1u,
              "Unaligned partial-rect DS resolve must fall back to SYSMEM (gmem=%llu sysmem=%llu)",
              (unsigned long long)ps.gmem_emitted, (unsigned long long)ps.sysmem_emitted);
    }

    // 5. Packed D24S8 single-aspect stencil resolve asked for GMEM -> must fall back to SYSMEM (write_mask=0x8).
    {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const auto batch = make_ds_resolve_batch(
            NM_RENDER_MODE_GMEM, 128, 128, 128, 128, 4, NM_FMT_DEPTH24_STENCIL8,
            NM_STORE_ACTION_DONT_CARE, NM_STORE_ACTION_MULTISAMPLE_RESOLVE, false, true);
        const NmEmitStatus st = emit(NM_ADRENO830_CHIP_ID, true, batch, &words);
        CHECK(st == NM_EMIT_OK, "A830 packed D24S8 single-aspect stencil resolve failed rc=%d [%s]", int(st), nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        CHECK(ps.gmem_emitted == 0u && ps.sysmem_emitted == 1u,
              "Packed D24S8 single-aspect stencil resolve must fall back to SYSMEM (gmem=%llu sysmem=%llu)",
              (unsigned long long)ps.gmem_emitted, (unsigned long long)ps.sysmem_emitted);
    }

    // 6. A740 parity: GMEM 4x D32S8 stencil resolve works identically on A740 emitter.
    {
        std::vector<uint32_t> words;
        const auto batch = make_ds_resolve_batch(
            NM_RENDER_MODE_GMEM, 128, 128, 128, 128, 4, NM_FMT_DEPTH32_FLOAT_STENCIL8,
            NM_STORE_ACTION_DONT_CARE, NM_STORE_ACTION_MULTISAMPLE_RESOLVE, false, true);
        const NmEmitStatus st = emit(0x43050a01u, false, batch, &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "A740 GMEM 4x D32S8 stencil resolve failed rc=%d [%s]",
              int(st), nm_pm4_a740_last_error_detail());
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
         kA840Scratch, true, 0x00024002u, 12288u, 36864u},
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
        } else if (k.chip == kA840 || k.chip == kA830) {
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

// Clear extent of a sysmem pass whose render area is smaller than its targets (iceland 0030). nm-gpubench's
// pass_fusion_matrix renders a 31 x 29 area (renderTargetWidth/Height, viewport and scissor) of 64 x 64 targets:
// pass 1 Clear + Store, pass 2 Load + Store, over a sentinel. Pixels outside the 32 x 32 tile "halo" must keep the
// sentinel; halo pixels may hold the sentinel or the clear colour. The checks below read the A2D clear rectangles
// (GRAS_A2D_DEST_BR) and the draw window (GRAS_SC_WINDOW_SCISSOR_BR) out of the emitted stream, mark the pixels of
// the 64 x 64 target the pass writes, and count them the way the scenario does. On the tablet (case ubpx1,
// 6 Dec) the A840 sysmem passes cleared the whole target: 3072 wrong pixels and 125 halo clear-colour pixels per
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
    constexpr uint32_t kA840 = 0x44050a31u, kA830 = NM_ADRENO830_CHIP_ID, kA740 = 0x43050a01u;
    constexpr uint32_t G = NM_RENDER_MODE_GMEM, Y = NM_RENDER_MODE_SYSMEM, C = NM_LOAD_ACTION_CLEAR;
    // GMEM asked: the pass sets no viewport or scissor (render area 31 x 29 of 64 x 64 targets), so the A840 rules
    // may take it; the scissored one (pass_fusion_matrix's own shape) stays in GMEM (iceland 0033).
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
        // iceland I76S (0045): WindowServer on the A840 asks every pass in sysmem (NATIVE_METAL_FORCE_SYSMEM's
        // shape), scissored UBWC compositor passes included: they keep the render-area clear of 0030.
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
        {"A740 linear, sysmem asked", kA740, false, {Y, 31, 29, 1, C, false, false, false, 64, 64}, true},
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
        // gen8: the render-area clear of 0030 applies to the A830 as well now that its FBF passes take sysmem.
        const bool clipped = area_on && (k.chip == kA840 || k.chip == kA830);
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

// GMEM scissor-union clip (upstream; iceland 0034 adds NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP=1): a Load + Store
// GMEM pass whose draw is scissored to a 64 x 64 corner replays only the tiles that touch the scissor, so it writes
// GRAS_SC_WINDOW_SCISSOR_BR (one per replayed tile) fewer times than the same pass scissored to the whole target. With
// the switch both replay every tile. Checked on the A840, linear and UBWC (the clip widens to the UBWC block).
void test_gmem_scissor_clip(bool clip_on) {
    constexpr uint32_t kA840 = 0x44050a31u;
    struct {
        const char *name;
        uint32_t chip;
        bool gen8;
        Pass pass;
    } const cases[] = {
        {"A840 linear 3392x2400", kA840, true, {NM_RENDER_MODE_GMEM, 3392, 2400, 1, NM_LOAD_ACTION_LOAD}},
        {"A840 UBWC 3392x2400", kA840, true, {NM_RENDER_MODE_GMEM, 3392, 2400, 1, NM_LOAD_ACTION_LOAD, true}},
    };
    const ScissorRect corner{0u, 0u, 64u, 64u};
    for (const auto &k : cases) {
        const uint32_t reg_win_br = k.gen8 ? 0x8236u : 0x80f1u;
        unsigned tiles[2] = {0u, 0u}; // [0] scissor = whole target, [1] scissor = 64 x 64 corner
        for (int i = 0; i < 2; ++i) {
            nm_pm4_a8xx_reset_pass_emit_stats();
            nm_pm4_a740_reset_pass_emit_stats();
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(k.chip, k.gen8, make_batch(k.pass, true, i ? &corner : nullptr), &words);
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

// iceland FBF (0038): a 256 x 256 pass into a linear BGRA8 target: BEGIN_PASS, BIND plain, [viewport + scissor],
// DRAW, BIND B, DRAW, DRAW, BIND plain, DRAW, END_PASS. B reads colour attachment 0 (framebuffer fetch: fs_flags
// bits 8-15 = the colour mask) when `fetch`, else B is the plain pipeline again.
std::vector<uint8_t> make_fbf_batch(uint32_t render_mode, bool fetch, bool scissor,
                                    bool explicit_feedback = false, bool ubwc = false) {
    constexpr uint32_t w = 256u, h = 256u;
    Pipe plain = blend_pipe();
    Pipe reader = blend_pipe();
    if (fetch) reader.pl.fs_flags |= (1u << 8);
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, kColorVa, static_cast<uint64_t>(w) * h * 4u, NM_FMT_BGRA8_UNORM, w, h, w * 4u),
        make_res(2, NM_RES_SHADER_BINARY, kVsVa, 4096),
        make_res(3, NM_RES_SHADER_BINARY, kFsVa, 4096),
    };
    NmA740Ubwc4Layout layout{};
    if (ubwc) {
        CHECK(nm_a740_compute_ubwc4_layout(w, h, NM_FMT_BGRA8_UNORM, 1, 1, 1, &layout) == NM_EMIT_OK, "FBF layout");
        ress[0].layout = NM_LAYOUT_UBWC_4;
        ress[0].visibility.capability_flags |= NM_VIS_UBWC_APPROVED_BY_BACKEND;
        ress[0].gpu_addr.size_bytes = layout.total_bo_bytes;
    }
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
    rp.colors[0].stride_bytes = ubwc ? layout.pixel_pitch : w * 4u;
    rp.colors[0].array_pitch_bytes = ubwc ? layout.pixel_layer_size : static_cast<uint64_t>(w) * h * 4u;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].layout = ubwc ? NM_LAYOUT_UBWC_4 : NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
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
        if (explicit_feedback) c.inline_args[2] = NM_BEGIN_PASS_FLAG_RASTER_ORDER_FEEDBACK;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{0, 0, 0, kColorVa, 2, 0});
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
    bind(reader_off, reader_bytes);
    draw();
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

// The drain of 0038, packet for packet (IbWriter::emit_a840_sysmem_fb_feedback_drain): how many packets it takes, 0 if there
// is none. It ends with a wait for the ME, except in a pass that orders only the draws that need it.
size_t fbf_drain_at(const std::vector<Op> &ops, size_t i) {
    if (i + 6u > ops.size()) return 0u;
    const auto ev = [&](size_t k, uint32_t e) { return ops[k].opcode == CP_EVENT_WRITE7 && ops[k].event == e; };
    if (!(ev(i, CCU_CLEAN_COLOR) && ev(i + 1u, CCU_CLEAN_DEPTH) && ev(i + 2u, CACHE_INVALIDATE7) &&
          ev(i + 3u, CCU_RESOLVE_CLEAN) && ops[i + 4u].opcode == CP_WAIT_MEM_WRITES &&
          ops[i + 5u].opcode == CP_WAIT_FOR_IDLE)) {
        return 0u;
    }
    return i + 6u < ops.size() && ops[i + 6u].opcode == CP_WAIT_FOR_ME ? 7u : 6u;
}

bool is_draw_op(uint32_t opcode) {
    return opcode == CP_DRAW_INDX_OFFSET || opcode == CP_DRAW_INDIRECT || opcode == CP_DRAW_INDX_INDIRECT ||
           opcode == CP_DRAW_INDIRECT_MULTI || opcode == CP_DRAW_AUTO;
}

// iceland FBF (0038). want_mode: the drain mode this run's environment asks for (0 off, 1 reading draws, 2 every draw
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
        bool explicit_feedback = false;
        bool ubwc = false;
    } const cases[] = {
        {"A829 GMEM fetch pass", NM_ADRENO829_CHIP_ID, NM_RENDER_MODE_GMEM, true, true, false, {0u, 0u, 0u}},
        {"A829 sysmem fetch pass", NM_ADRENO829_CHIP_ID, NM_RENDER_MODE_SYSMEM, true, false, true, {0u, 2u, 4u}},
        {"A829 explicit feedback", NM_ADRENO829_CHIP_ID, NM_RENDER_MODE_SYSMEM, true, true, true, {0u, 2u, 4u}, true},
        {"A829 compressed feedback", NM_ADRENO829_CHIP_ID, NM_RENDER_MODE_SYSMEM, true, true, true, {0u, 2u, 4u}, false, true},
        {"A829 sysmem plain pass", NM_ADRENO829_CHIP_ID, NM_RENDER_MODE_SYSMEM, false, true, true, {0u, 0u, 0u}},
        {"A840 sysmem fetch pass", kA840, NM_RENDER_MODE_SYSMEM, true, false, true, {0u, 2u, 4u}},
        {"A840 sysmem fetch scissored", kA840, NM_RENDER_MODE_SYSMEM, true, true, true, {0u, 2u, 4u}},
        {"A840 sysmem plain pass", kA840, NM_RENDER_MODE_SYSMEM, false, false, true, {0u, 0u, 0u}},
        {"A840 GMEM fetch pass", kA840, NM_RENDER_MODE_GMEM, true, true, false, {0u, 0u, 0u}},
        {"A830 sysmem fetch pass", kA830, NM_RENDER_MODE_SYSMEM, true, false, true, {0u, 2u, 4u}},
        {"A830 GMEM fetch pass", kA830, NM_RENDER_MODE_GMEM, true, false, false, {0u, 0u, 0u}},
    };
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(k.chip, true, make_fbf_batch(k.mode, k.fetch, k.scissor, k.explicit_feedback, k.ubwc), &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        CHECK(ps.sysmem_emitted == (k.want_sysmem ? 1u : 0u) && ps.gmem_emitted == (k.want_sysmem ? 0u : 1u),
              "%s: gmem=%llu sysmem=%llu, want %s", k.name, static_cast<unsigned long long>(ps.gmem_emitted),
              static_cast<unsigned long long>(ps.sysmem_emitted), k.want_sysmem ? "sysmem" : "GMEM");
        const std::vector<Op> ops = decode_pkt7(words);
        const bool scoped = k.chip == NM_ADRENO829_CHIP_ID && k.want_sysmem && k.fetch && !k.explicit_feedback &&
                            want_mode == 1u && !spm;
        unsigned drains = 0u, draws = 0u, drained = 0u, orphan = 0u;
        bool pending = false;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (const size_t n = fbf_drain_at(ops, i)) {
                CHECK(n == (scoped ? 6u : 7u), "%s: the drain takes %zu packets", k.name, n);
                if (pending) ++orphan;
                pending = true;
                ++drains;
                i += n - 1u;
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
        const bool gen8_sys = k.want_sysmem; // all cases here use the A8XX emitter
        const uint64_t want_fetch = (gen8_sys && k.fetch) ? 2u : 0u;
        const uint64_t want_passes = (gen8_sys && k.fetch) ? 1u : 0u;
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
                if (const size_t len = fbf_drain_at(ops, i)) {
                    p = true;
                    i += len - 1u;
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
        if (k.chip == NM_ADRENO829_CHIP_ID || k.chip == kA840) {
            for (const auto &r : reg_writes(words)) {
                if (r.first == kRegGrasScCntl) spm_field = (r.second & A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__MASK) >>
                                                           A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__SHIFT;
            }
            // Mesa tu_pipeline.cc:4503-4520 orders GMEM on overlap. The
            // sysmem diagnostic must never change the tiled rule.
            const bool overlap = k.want_sysmem ? spm : k.chip == NM_ADRENO829_CHIP_ID;
            const uint32_t want_spm = !k.fetch ? static_cast<uint32_t>(NO_FLUSH)
                                      : overlap ? static_cast<uint32_t>(FLUSH_PER_OVERLAP)
                                              : static_cast<uint32_t>(FLUSH_PER_OVERLAP_AND_OVERWRITE);
            // Compare the hardware state at the draw, not just the last
            // register write. The two middle draws read colour, the outer two do not.
            CHECK(nm_pm4_a8xx_get_a829_mixed_passes() == (scoped ? 1u : 0u),
                  "%s: wrong mixed pass count", k.name);
            if (k.want_sysmem) {
                unsigned index = 0;
                for (size_t i = 0; i < words.size();) {
                    const uint32_t h = words[i];
                    const bool pkt7 = (h >> 28) == 7u;
                    if (pkt7 && is_draw_op((h >> 16) & 0x7fu)) {
                        uint32_t actual = ~0u;
                        for (const auto &r : reg_writes({words.begin(), words.begin() + i})) {
                            if (r.first == kRegGrasScCntl)
                                actual = (r.second & A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__MASK) >>
                                         A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__SHIFT;
                        }
                        const uint32_t expected = scoped && (index == 0 || index == 3) ? 0u : want_spm;
                        CHECK(actual == expected, "%s draw %u: SPM=%u, want %u", k.name, index, actual, expected);
                        ++index;
                    }
                    i += 1u + (pkt7 ? h & 0x7fffu : (h >> 28) == 4u ? h & 0x7fu : 0u);
                }
                CHECK(index == 4, "%s: expected four draws, got %u", k.name, index);
            } else {
                CHECK(spm_field == want_spm, "%s: GMEM SPM=%u, want %u", k.name, spm_field, want_spm);
            }
        }
        std::printf("%-30s draws=%u drains=%u drained=%u fbd=%llu fetch_draws=%llu passes=%llu spm=%d\n", k.name, draws,
                    drains, drained, static_cast<unsigned long long>(fs.drained_draws),
                    static_cast<unsigned long long>(fs.fetch_draws), static_cast<unsigned long long>(fs.passes),
                    spm_field == ~0u ? -1 : static_cast<int>(spm_field));
    }
}

// A system memory pass of the A829 as QuartzCore fills paths: c0 the surface, c1 and c2 transient. Draws, each with its own
// pipeline: 0 writes c0; 1 adds into c2; 2 reads c2, writes c0 and c2; 3 adds into c2; 4 reads c2, writes c0. The front end's
// read barrier goes before 2 and 4. c1 is used by none of them, unless `use_c1` has draw 0 write it.
enum class PathPair { None, Adjacent, Overlap, MissingBounds, Fence, ClearFirst };
std::vector<uint8_t> make_targets_batch(uint64_t c1_va, bool use_c1, PathPair pair = PathPair::None) {
    constexpr uint32_t w = 256u, h = 256u;
    struct { uint64_t va; uint16_t fmt; uint32_t bpp; } const targets[3] = {
        {kColorVa, NM_FMT_BGRA8_UNORM, 4u}, {c1_va, NM_FMT_RGBA16_FLOAT, 8u}, {c1_va + 0x100000ULL, NM_FMT_R32_FLOAT, 4u}};
    std::vector<NmResourceDescriptor> ress;
    NmRenderPassBeginPayload rp{};
    rp.render_mode = NM_RENDER_MODE_SYSMEM;
    rp.color_count = 3;
    rp.sample_count = 1;
    rp.render_width = w;
    rp.render_height = h;
    for (uint32_t i = 0; i < 3u; ++i) {
        const auto &t = targets[i];
        ress.push_back(make_res(i + 1u, NM_RES_TEXTURE_2D, t.va, static_cast<uint64_t>(w) * h * t.bpp, t.fmt, w, h, w * t.bpp));
        auto &c = rp.colors[i];
        c.va = t.va;
        c.size_bytes = static_cast<uint64_t>(w) * h * t.bpp;
        c.width = w;
        c.height = h;
        c.stride_bytes = w * t.bpp;
        c.array_pitch_bytes = w * h * t.bpp;
        c.pixel_format = t.fmt;
        c.layout = NM_LAYOUT_LINEAR;
        c.load_action = i == 0u ? NM_LOAD_ACTION_LOAD : i == 1u ? NM_LOAD_ACTION_DONT_CARE : NM_LOAD_ACTION_CLEAR;
        c.store_action = i == 0u ? NM_STORE_ACTION_STORE : NM_STORE_ACTION_DONT_CARE;
    }
    ress.push_back(make_res(4, NM_RES_SHADER_BINARY, kVsVa, 4096));
    ress.push_back(make_res(5, NM_RES_SHADER_BINARY, kFsVa, 4096));

    // writes: the targets the shader has an output for. A reading pipeline keeps the full write mask on a target it has no
    // output for, as QuartzCore's do.
    const auto pipe = [&](uint32_t reads, uint32_t writes, uint32_t adds) {
        Pipe p = blend_pipe();
        p.pl.fs_flags |= reads << 8;
        p.mrt.mrt_count = 3;
        for (uint32_t i = 0; i < 3u; ++i) {
            auto &m = p.mrt.mrts[i];
            m = NmRenderPipelineMrtState{};
            m.pixel_format = targets[i].fmt;
            m.color_write_mask = 0xF;
            m.ps_output_regid = (writes & (1u << i)) ? static_cast<uint8_t>(0x21u + 4u * i) : 0xFCu;
            m.blend_enable = (adds & (1u << i)) ? 1u : 0u;
            m.src_rgb_factor = m.src_alpha_factor = NM_BLEND_ONE;
            m.dst_rgb_factor = m.dst_alpha_factor = m.blend_enable ? NM_BLEND_ONE : NM_BLEND_ZERO;
            if (!(writes & (1u << i)) && !(reads & (1u << i))) m.color_write_mask = 0;
        }
        return p;
    };
    Pipe pipes[5] = {pipe(0u, use_c1 ? 3u : 1u, 0u), pipe(0u, 4u, 4u), pipe(4u, 5u, 0u), pipe(0u, 4u, 4u), pipe(4u, 1u, 0u)};
    if (pair != PathPair::None) {
        // clearRect is a c0 feedback draw. Gen8 omits its front-end
        // barrier because it is the first draw of the pass.
        if (pair == PathPair::ClearFirst) pipes[0] = pipe(1u, 1u, 0u);
        pipes[4] = pipes[2];
        for (auto &p : pipes) p.pl.fs_flags |= NM_FS_PATH_DRAW;
        pipes[2].pl.fs_flags |= NM_FS_PATH_RECT;
        pipes[4].pl.fs_flags |= NM_FS_PATH_RECT;
    }

    std::vector<uint8_t> payload;
    const auto push = [&](const void *v, size_t n) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + n);
        std::memcpy(payload.data() + off, v, n);
        return off;
    };
    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    const auto base = [](uint16_t opcode) {
        NmCommandRecord c{};
        c.opcode = opcode;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        return c;
    };
    NmCommandRecord begin = base(NM_CMD_BEGIN_PASS);
    begin.resource_count = 3;
    begin.payload_offset = push(&rp, sizeof(rp));
    begin.payload_bytes = sizeof(rp);
    begin.inline_args[0] = 1;
    begin.inline_args[1] = 1;
    cmds.push_back(begin);
    for (uint32_t i = 0; i < 3u; ++i) rels.push_back(NmRelocEntry{0, i, 0, targets[i].va, 2, 0});
    for (uint32_t d = 0; d < 5u; ++d) {
        NmCommandRecord b = base(NM_CMD_BIND_RENDER_PIPELINE);
        b.resource_start = 3;
        b.resource_count = 2;
        b.payload_offset = push(&pipes[d].pl, sizeof(pipes[d].pl));
        push(&pipes[d].mrt, sizeof(pipes[d].mrt));
        push(&pipes[d].link, sizeof(pipes[d].link));
        push(&pipes[d].ext2, sizeof(pipes[d].ext2));
        b.payload_bytes = static_cast<uint32_t>(payload.size()) - b.payload_offset;
        const uint32_t ci = static_cast<uint32_t>(cmds.size());
        cmds.push_back(b);
        rels.push_back(NmRelocEntry{ci, 3, 0, kVsVa, 4, 0});
        rels.push_back(NmRelocEntry{ci, 4, 0, kFsVa, 4, 0});
        if (pair != PathPair::None && (d == 0 || d == 3)) {
            NmViewportScissorPayload vp{};
            vp.width = w;
            vp.height = h;
            vp.zfar = 1.0f;
            vp.viewport_count = 1;
            vp.guardband_horz = vp.guardband_vert = 511;
            vp.scissor_x = d == 0 ? 11 : 19;
            vp.scissor_w = w - vp.scissor_x;
            vp.scissor_h = h;
            NmCommandRecord sc = base(NM_CMD_SET_VIEWPORT_SCISSOR);
            sc.payload_offset = push(&vp, sizeof(vp));
            sc.payload_bytes = sizeof(vp);
            cmds.push_back(sc);
        }
        if (pair == PathPair::Fence && d == 3) cmds.push_back(base(NM_CMD_WAIT_FENCE));
        if (d == 2u || d == 4u) {
            NmCommandRecord c = base(NM_CMD_BARRIER);
            c.flags |= NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            c.inline_args[0] = 1;
            cmds.push_back(c);
        }
        NmCommandRecord c = base(NM_CMD_DRAW_PRIMITIVES);
        c.inline_args[0] = NM_PRIM_TRIANGLE_STRIP;
        c.inline_args[1] = 4ULL << 32;
        c.inline_args[2] = 1ULL;
        if (pair != PathPair::None) {
            c.inline_args[2] = d + 1; // identify the original draw in CP_DRAW_INDX_OFFSET
            if (d == 2) c.inline_args[3] = 0x0040004000200020ULL;
            if (d == 4 && pair != PathPair::MissingBounds)
                c.inline_args[3] = pair == PathPair::Overlap ? 0x004000600020003fULL : 0x0040006000200040ULL;
        }
        cmds.push_back(c);
    }
    NmCommandRecord end{};
    end.opcode = NM_CMD_END_PASS;
    end.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    end.pass_id = 1;
    end.inline_args[0] = 1;
    cmds.push_back(end);
    return build_batch(cmds, ress, rels, payload);
}

// X=[32,64) and [64,96) can share a drain. Move the second add before
// the first blit and restore the first blit's inherited scissor. One pixel
// of overlap, missing bounds or a fence keeps the original order.
void test_path_order() {
    for (auto pair : {PathPair::Adjacent, PathPair::Overlap, PathPair::MissingBounds, PathPair::Fence, PathPair::ClearFirst}) {
        const auto batch = make_targets_batch(0x1a0000000ULL, false, pair);
        std::vector<uint32_t> words;
        nm_pm4_a8xx_reset_pass_emit_stats();
        CHECK(emit(NM_ADRENO829_CHIP_ID, true, batch, &words) == NM_EMIT_OK,
              "A829 paths: %s", nm_pm4_a8xx_last_error_detail());
        std::vector<uint32_t> order, drains;
        uint32_t scissor = ~0u;
        for (size_t i = 0; i < words.size();) {
            const uint32_t head = words[i], op = (head >> 16) & 0x7fu;
            const bool pkt7 = (head >> 28) == 7u;
            const uint32_t n = pkt7 ? head & 0x7fffu : (head >> 28) == 4u ? head & 0x7fu : 0u;
            if (!pkt7 && ((head >> 8) & 0x3ffffu) == REG_A8XX_GRAS_SC_SCREEN_SCISSOR(0))
                scissor = words[i + 1] & 0xffffu;
            if (pkt7 && op == CP_EVENT_WRITE7 && !order.empty() && order.size() < 5 &&
                (words[i + 1] & CP_EVENT_WRITE7_0_EVENT__MASK) == CCU_RESOLVE_CLEAN)
                drains.push_back(static_cast<uint32_t>(order.size()));
            if (pkt7 && op == CP_DRAW_INDX_OFFSET) {
                const auto id = words[i + 2];
                CHECK(scissor == (id <= 3 ? 11u : 19u), "A829 paths: draw %u has scissor %u", id, scissor);
                order.push_back(id);
            }
            i += n + 1;
        }
        const bool shared = pair == PathPair::Adjacent || pair == PathPair::ClearFirst;
        if (pair == PathPair::ClearFirst) {
            NmPm4A840FbFetchDrainStats stats{};
            nm_pm4_a8xx_get_a840_fb_fetch_drain(&stats);
            CHECK(stats.fetch_draws == 3 && stats.drained_draws == 2,
                  "A829 clear: preserve the initial drain, then share one between both blits");
        }
        const std::vector<uint32_t> want = shared ? std::vector<uint32_t>{1, 2, 4, 3, 5}
                                                  : std::vector<uint32_t>{1, 2, 3, 4, 5};
        CHECK(order == want, "A829 paths: incorrect order (case %u)", unsigned(pair));
        if (pair != PathPair::Fence) {
            const std::vector<uint32_t> waits = shared ? std::vector<uint32_t>{3} : std::vector<uint32_t>{2, 4};
            CHECK(drains == waits, "A829 paths: incorrect drain positions (case %u)", unsigned(pair));
        }
    }
}

// Such a pass waits once before each reading draw and nowhere else, orders only the draw that writes what it reads, and
// leaves out the transient target nobody uses.
void test_targets_pass() {
    constexpr uint32_t kRegGrasScCntl = 0x8230u;
    constexpr uint64_t kC1Va = 0x1a0000000ULL;
    for (const bool use_c1 : {false, true}) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const NmEmitStatus st = emit(NM_ADRENO829_CHIP_ID, true, make_targets_batch(kC1Va, use_c1), &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "A829 three targets: emit rc=%d [%s]", static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        CHECK(nm_pm4_a8xx_get_a829_mixed_passes() == 1u, "A829 three targets: not a mixed pass");
        // Walk the stream: what happened since the draw before, and the prim mode each draw sees.
        unsigned draw = 0u, drains = 0u, waits = 0u, cleans = 0u;
        uint32_t mode = ~0u;
        bool c1_seen = false;
        for (size_t i = 0; i < words.size();) {
            const uint32_t head = words[i], op = (head >> 16) & 0x7Fu;
            const bool pkt7 = (head >> 28) == 7u;
            const uint32_t count = pkt7 ? head & 0x7FFFu : (head >> 28) == 4u ? head & 0x7Fu : 0u;
            for (uint32_t k = 1; k <= count; ++k) c1_seen = c1_seen || words[i + k] == static_cast<uint32_t>(kC1Va);
            if (!pkt7 && count != 0u) {
                const uint32_t reg = (head >> 8) & 0x3FFFFu;
                if (kRegGrasScCntl >= reg && kRegGrasScCntl < reg + count) {
                    mode = (words[i + 1u + kRegGrasScCntl - reg] & A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__MASK) >>
                           A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__SHIFT;
                }
            } else if (pkt7 && op == CP_WAIT_FOR_IDLE) {
                ++waits;
            } else if (pkt7 && op == CP_EVENT_WRITE7) {
                const uint32_t ev = (words[i + 1u] & CP_EVENT_WRITE7_0_EVENT__MASK) >> CP_EVENT_WRITE7_0_EVENT__SHIFT;
                if (ev == CCU_CLEAN_COLOR) ++cleans;
                if (ev == CCU_RESOLVE_CLEAN) ++drains;
            } else if (pkt7 && is_draw_op(op)) {
                const bool reads = draw == 2u || draw == 4u;
                if (draw != 0u) {   // before the first draw stands the start of the pass
                    CHECK(waits == (reads ? 1u : 0u) && cleans == waits && drains == waits,
                          "A829 three targets, draw %u: %u waits, %u cleans, %u drains before it", draw, waits, cleans, drains);
                }
                const uint32_t want = draw == 2u ? static_cast<uint32_t>(FLUSH_PER_OVERLAP_AND_OVERWRITE) : 0u;
                CHECK(mode == want, "A829 three targets, draw %u: prim mode %u, want %u", draw, mode, want);
                ++draw;
                waits = cleans = drains = 0u;
            }
            i += 1u + count;
        }
        CHECK(draw == 5u, "A829 three targets: %u draws", draw);
        CHECK(c1_seen == use_c1, "A829 three targets: the second target is %s", c1_seen ? "bound" : "not bound");
    }
    std::printf("%-30s waits only before the reading draws, unused transient target left out\n", "A829 three targets");
}

// iceland NMPERF (0041): the A840 sysmem-first rule beyond the pass-mode table: a large linear pass and a depth pass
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
        bool has_sc_rect = false;
        ScissorRect sc_rect{0, 0, 0, 0};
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
        {"A830 linear 3392x2400 9 draws", kA830, 0, {G, 3392, 2400, 9, L}, false, {false, true, true},
         {false, false, false}, false},
        // Y900 A830 Phase 2 + Wave E-2 hybrid GMEM retention: >=2MP linear Clear multi-draw (<=4 tiles)
        // stays in GMEM in mode 1 both without scissor and with a full-screen equivalent scissor
        // [0, 0, W, H], while partial scissor, single-draw, depth, Load, and mode 2 stay SYSMEM.
        {"A830 linear 3840x2560 4d Clear", kA830, 0, {G, 3840, 2560, 4, NM_LOAD_ACTION_CLEAR}, false,
         {false, false, true}, {false, false, false}, false},
        {"A830 linear 3840x2560 4d fullsc", kA830, 0, {G, 3840, 2560, 4, NM_LOAD_ACTION_CLEAR}, true,
         {false, false, true}, {false, false, false}, false},
        {"A830 linear 3840x2560 4d partsc", kA830, 0, {G, 3840, 2560, 4, NM_LOAD_ACTION_CLEAR}, true,
         {false, true, true}, {false, false, false}, false, true, {100, 100, 800, 600}},
        {"A830 linear 3840x2560 1d Clear", kA830, 0, {G, 3840, 2560, 1, NM_LOAD_ACTION_CLEAR}, false,
         {false, true, true}, {false, false, false}, false},
        {"A830 linear 1920x1280 4d Clr+DS", kA830, 0, {G, 1920, 1280, 4, NM_LOAD_ACTION_CLEAR, false, true}, false,
         {false, true, true}, {false, false, false}, false},
    };
    const bool a830_lcg_off = []() {
        const char *e = std::getenv("NATIVE_METAL_A830_LINEAR_CLEAR_GMEM");
        return e && e[0] == '0' && e[1] == '\0';
    }();
    const bool a830_fullsc_off = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_A830_FULLSCREEN_SCISSOR_GMEM");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    for (const auto &k : cases) {
        nm_pm4_a8xx_reset_pass_emit_stats();
        std::vector<uint32_t> words;
        const std::vector<uint8_t> batch =
            k.kind == 1 ? make_fbf_batch(k.pass.mode, true, k.scissored)
                        : make_batch(k.pass, k.scissored, k.has_sc_rect ? &k.sc_rect : nullptr);
        const NmEmitStatus st = emit(k.chip, true, batch, &words);
        CHECK(st == NM_EMIT_OK && !words.empty(), "%s: emit rc=%d [%s]", k.name, static_cast<int>(st),
              nm_pm4_a8xx_last_error_detail());
        NmPm4PassEmitStats ps{};
        nm_pm4_a8xx_get_pass_emit_stats(&ps);
        NmPm4A840SysmemFirstStats sf{};
        nm_pm4_a8xx_get_a840_sysmem_first(&sf);
        const bool is_a830_lcg_case = std::strcmp(k.name, "A830 linear 3840x2560 4d Clear") == 0;
        const bool is_a830_fullsc_case = std::strcmp(k.name, "A830 linear 3840x2560 4d fullsc") == 0;
        const bool first = ((is_a830_lcg_case && a830_lcg_off && sf_mode == 1u) ||
                            (is_a830_fullsc_case && (a830_lcg_off || a830_fullsc_off) && sf_mode == 1u))
                               ? true
                               : k.want_first[sf_mode];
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

void test_a830_vsc_binning_correctness(bool expect_vsc) {
    constexpr uint32_t kA830 = NM_ADRENO830_CHIP_ID;
    constexpr uint64_t kSdsVa = 0x0000000118200000ULL;
    constexpr uint64_t kVscVa = 0x000000011A000000ULL;
    constexpr uint32_t kSdsDwords = 64u;
    constexpr uint32_t kRegVpcSoOverrideA8xx = 0x9305u;
    constexpr uint32_t kRegSpPsCntl0 = 0xa980u;
    constexpr uint32_t kRegSpPsConstCfg = 0xab03u;
    constexpr uint32_t kRegSpPsCfg = 0xab04u;

    // 4x MSAA GMEM multi-tile pass with Group-0 rendering SDS attached to BIND_RENDER_PIPELINE.
    Pass p{NM_RENDER_MODE_GMEM, 1024, 768, 4, NM_LOAD_ACTION_CLEAR, false, true};
    p.samples = 4;
    std::vector<uint8_t> batch = make_batch(p, true);
    // Patch BIND_RENDER_PIPELINE's inline_args[2..3] to attach Group-0 SDS.
    NmCommandBatchHeader hdr{};
    std::memcpy(&hdr, batch.data(), sizeof(hdr));
    bool patched_sds = false;
    for (uint32_t i = 0; i < hdr.command_count; ++i) {
        const size_t off = hdr.commands_offset + static_cast<size_t>(i) * sizeof(NmCommandRecord);
        NmCommandRecord rec{};
        std::memcpy(&rec, batch.data() + off, sizeof(rec));
        if (rec.opcode == NM_CMD_BIND_RENDER_PIPELINE) {
            rec.inline_args[2] = kSdsVa;
            rec.inline_args[3] = kSdsDwords;
            std::memcpy(batch.data() + off, &rec, sizeof(rec));
            patched_sds = true;
            break;
        }
    }
    CHECK(patched_sds, "VSC test: failed to patch BIND_RENDER_PIPELINE SDS");

    NmPm4EmitConfig cfg = live_cfg(kA830);
    cfg.vsc_bo_va = kVscVa;
    cfg.vsc_bo_bytes = 8u << 20;
    NmPm4SegmentedResult res{};
    nm_pm4_a8xx_reset_pass_emit_stats();
    const NmEmitStatus st = nm_pm4_a8xx_emit_batch_inprocess_borrowed(batch.data(), batch.size(), kAsGen, &cfg, &res);
    CHECK(st == NM_EMIT_OK && res.word_count > 0u, "A830 VSC emit failed rc=%d [%s]", static_cast<int>(st),
          nm_pm4_a8xx_last_error_detail());
    std::vector<uint32_t> ib1(res.words, res.words + res.word_count);
    std::vector<uint32_t> ib2;
    if (res.ib2_words && res.ib2_word_count > 0u) {
        ib2.assign(res.ib2_words, res.ib2_words + res.ib2_word_count);
    }
    std::vector<NmPm4Ib2Patch> patches;
    if (res.ib2_patches && res.ib2_patch_count > 0u) {
        patches.assign(res.ib2_patches, res.ib2_patches + res.ib2_patch_count);
    }
    nm_pm4_a8xx_release_borrowed();

    // 1. Inspect IB1 packet sequence around VSC_BINNING_START, VSC_BINNING_END, and pass epilogue.
    size_t bin_start_idx = SIZE_MAX, bin_end_idx = SIZE_MAX, last_bin_data5_idx = SIZE_MAX;
    bool saw_disable_all_before_bin = false;
    bool saw_vpc_so_disable_before_bin = false;
    bool saw_ps_cfg_off_before_bin = false;
    bool saw_ps_const_off_before_bin = false;
    bool saw_ps_cntl0_zero_before_bin = false;
    bool saw_cache_clean_wmw_after_bin_end = false;
    uint32_t epilogue_vis_override = ~0u;
    uint32_t epilogue_set_mode = ~0u;
    uint32_t epilogue_skip_glob = ~0u;
    uint32_t epilogue_skip_loc = ~0u;
    uint32_t epilogue_vpc_so = ~0u;
    uint32_t epilogue_marker = ~0u;

    std::vector<size_t> pkt_offsets;
    for (size_t i = 0; i < ib1.size();) {
        pkt_offsets.push_back(i);
        const uint32_t w = ib1[i];
        if ((w >> 28) == 7u) {
            const uint32_t cnt = w & 0x7FFFu;
            const uint32_t opc = (w >> 16) & 0x7Fu;
            if (opc == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < ib1.size()) {
                const uint32_t ev = (ib1[i + 1u] & CP_EVENT_WRITE7_0_EVENT__MASK) >> CP_EVENT_WRITE7_0_EVENT__SHIFT;
                if (ev == VSC_BINNING_START && bin_start_idx == SIZE_MAX) bin_start_idx = i;
                if (ev == VSC_BINNING_END && bin_end_idx == SIZE_MAX) bin_end_idx = i;
            }
            if (opc == CP_SET_BIN_DATA5_OFFSET) last_bin_data5_idx = i;
            i += 1u + cnt;
        } else if ((w >> 28) == 4u) {
            i += 1u + (w & 0x7Fu);
        } else {
            i += 1u;
        }
    }
    if (!expect_vsc) {
        CHECK(bin_start_idx == SIZE_MAX && bin_end_idx == SIZE_MAX && last_bin_data5_idx == SIZE_MAX,
              "A830 HW VSC should be OFF by default (start=%zu end=%zu bin_data5=%zu)", bin_start_idx, bin_end_idx,
              last_bin_data5_idx);
        std::printf("PASS: A830 Gen8 HW VSC is OFF by default\n");
        return;
    }
    CHECK(bin_start_idx != SIZE_MAX && bin_end_idx != SIZE_MAX && last_bin_data5_idx != SIZE_MAX,
          "A830 VSC pass missing binning markers (start=%zu end=%zu bin_data5=%zu)", bin_start_idx, bin_end_idx,
          last_bin_data5_idx);

    for (size_t idx : pkt_offsets) {
        const uint32_t w = ib1[idx];
        if ((w >> 28) == 7u) {
            const uint32_t cnt = w & 0x7FFFu;
            const uint32_t opc = (w >> 16) & 0x7Fu;
            if (idx < bin_start_idx && opc == CP_SET_DRAW_STATE && cnt >= 3u &&
                (ib1[idx + 1u] & CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS) != 0u) {
                saw_disable_all_before_bin = true;
            }
            if (idx > last_bin_data5_idx) {
                if (opc == CP_SET_VISIBILITY_OVERRIDE && cnt >= 1u) epilogue_vis_override = ib1[idx + 1u];
                if (opc == CP_SET_MODE && cnt >= 1u) epilogue_set_mode = ib1[idx + 1u];
                if (opc == CP_SKIP_IB2_ENABLE_GLOBAL && cnt >= 1u) epilogue_skip_glob = ib1[idx + 1u];
                if (opc == CP_SKIP_IB2_ENABLE_LOCAL && cnt >= 1u) epilogue_skip_loc = ib1[idx + 1u];
                if (opc == CP_SET_MARKER && cnt >= 1u) epilogue_marker = ib1[idx + 1u] & 0xFu;
            }
        } else if ((w >> 28) == 4u) {
            const uint32_t cnt = w & 0x7Fu;
            const uint32_t base = (w >> 8) & 0x3FFFFu;
            for (uint32_t k = 0; k < cnt && idx + 1u + k < ib1.size(); ++k) {
                const uint32_t reg = base + k;
                const uint32_t val = ib1[idx + 1u + k];
                if (idx < bin_start_idx) {
                    if (reg == kRegVpcSoOverrideA8xx && (val & 1u) != 0u) saw_vpc_so_disable_before_bin = true;
                    if (reg == kRegSpPsCfg && val == 0u) saw_ps_cfg_off_before_bin = true;
                    if (reg == kRegSpPsConstCfg && val == 0u) saw_ps_const_off_before_bin = true;
                    if (reg == kRegSpPsCntl0 && val == 0u) saw_ps_cntl0_zero_before_bin = true;
                }
                if (idx > last_bin_data5_idx && reg == kRegVpcSoOverrideA8xx) {
                    epilogue_vpc_so = val;
                }
            }
        }
    }
    // Check CACHE_CLEAN -> CP_WAIT_MEM_WRITES -> CP_WAIT_FOR_IDLE -> CP_WAIT_FOR_ME right after VSC_BINNING_END.
    if (bin_end_idx != SIZE_MAX) {
        std::vector<uint32_t> tail_ib1(ib1.begin() + static_cast<ptrdiff_t>(bin_end_idx), ib1.end());
        const std::vector<Op> ops = decode_pkt7(tail_ib1);
        for (size_t i = 0; i + 3u < ops.size(); ++i) {
            if (ops[i].opcode == CP_EVENT_WRITE7 && ops[i].event == CACHE_CLEAN &&
                ops[i + 1u].opcode == CP_WAIT_MEM_WRITES && ops[i + 2u].opcode == CP_WAIT_FOR_IDLE &&
                ops[i + 3u].opcode == CP_WAIT_FOR_ME) {
                saw_cache_clean_wmw_after_bin_end = true;
                break;
            }
        }
    }
    CHECK(saw_disable_all_before_bin && saw_vpc_so_disable_before_bin && saw_ps_cfg_off_before_bin &&
              saw_ps_const_off_before_bin && saw_ps_cntl0_zero_before_bin,
          "A830 VSC binning begin missing state isolation (ds=%d so=%d ps_cfg=%d ps_const=%d ps_cntl0=%d)",
          saw_disable_all_before_bin, saw_vpc_so_disable_before_bin, saw_ps_cfg_off_before_bin,
          saw_ps_const_off_before_bin, saw_ps_cntl0_zero_before_bin);
    CHECK(saw_cache_clean_wmw_after_bin_end,
          "A830 VSC binning end missing CACHE_CLEAN -> CP_WAIT_MEM_WRITES -> WFI -> WAIT_FOR_ME");
    CHECK(epilogue_vis_override == 1u && epilogue_set_mode == 0u && epilogue_skip_glob == 0u &&
              epilogue_skip_loc == 0u && (epilogue_vpc_so & 1u) == 1u &&
              epilogue_marker == static_cast<uint32_t>(RM6_DIRECT_RENDER),
          "A830 VSC pass epilogue mismatch (vis=%u mode=%u sg=%u sl=%u so=0x%x marker=%u)", epilogue_vis_override,
          epilogue_set_mode, epilogue_skip_glob, epilogue_skip_loc, epilogue_vpc_so, epilogue_marker);

    // 2. Inspect IB2: patch 0 is binning_body_batch (no Group-0 rendering SDS, FS disabled),
    //    patch 1 is rendering body_batch (binds Group-0 rendering SDS).
    CHECK(patches.size() >= 2u, "A830 VSC expected >=2 IB2 patches (binning + tiles), got %zu", patches.size());
    if (patches.size() >= 2u) {
        auto slice_ib2 = [&](const NmPm4Ib2Patch &pt) {
            return std::vector<uint32_t>(ib2.begin() + pt.ib2_word_offset,
                                         ib2.begin() + pt.ib2_word_offset + pt.ib2_word_count);
        };
        const std::vector<uint32_t> bin_ib2 = slice_ib2(patches[0]);
        const std::vector<uint32_t> ren_ib2 = slice_ib2(patches[1]);
        unsigned bin_sds_binds = 0u, bin_draws = 0u, ren_sds_binds = 0u, ren_draws = 0u;
        for (size_t i = 0; i < bin_ib2.size();) {
            const uint32_t w = bin_ib2[i];
            if ((w >> 28) == 7u) {
                const uint32_t cnt = w & 0x7FFFu;
                const uint32_t opc = (w >> 16) & 0x7Fu;
                if (opc == CP_SET_DRAW_STATE && cnt >= 3u &&
                    (bin_ib2[i + 1u] & CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS) == 0u) {
                    ++bin_sds_binds;
                }
                if (is_draw_op(opc)) ++bin_draws;
                i += 1u + cnt;
            } else if ((w >> 28) == 4u) {
                i += 1u + (w & 0x7Fu);
            } else {
                i += 1u;
            }
        }
        bool bin_ps_enabled = false;
        for (const auto &[reg, val] : reg_writes(bin_ib2)) {
            if (reg == kRegSpPsCfg && (val & A6XX_SP_PS_CONFIG_ENABLED) != 0u) bin_ps_enabled = true;
            if (reg == kRegSpPsConstCfg && (val & A6XX_SP_PS_CONST_CONFIG_ENABLED) != 0u) bin_ps_enabled = true;
            if (reg == kRegSpPsCntl0 && val != 0u) bin_ps_enabled = true;
        }
        for (size_t i = 0; i < ren_ib2.size();) {
            const uint32_t w = ren_ib2[i];
            if ((w >> 28) == 7u) {
                const uint32_t cnt = w & 0x7FFFu;
                const uint32_t opc = (w >> 16) & 0x7Fu;
                if (opc == CP_SET_DRAW_STATE && cnt >= 3u &&
                    (ren_ib2[i + 1u] & CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS) == 0u) {
                    ++ren_sds_binds;
                }
                if (is_draw_op(opc)) ++ren_draws;
                i += 1u + cnt;
            } else if ((w >> 28) == 4u) {
                i += 1u + (w & 0x7Fu);
            } else {
                i += 1u;
            }
        }
        CHECK(bin_sds_binds == 0u && !bin_ps_enabled && bin_draws == 4u,
              "A830 VSC binning IB2 violated isolation (sds_binds=%u ps_enabled=%d draws=%u)", bin_sds_binds,
              bin_ps_enabled, bin_draws);
        CHECK(ren_sds_binds >= 1u && ren_draws == 4u,
              "A830 VSC rendering IB2 missing SDS or draws (sds_binds=%u draws=%u)", ren_sds_binds, ren_draws);
    }
    std::printf("PASS: A830 Gen8 HW VSC binning isolation, CACHE_CLEAN+WAIT_MEM_WRITES, and epilogue restore\n");
}

// A fast compute prefix must still set up the shared shader controls and
// invalidate caches, even on the first job after a context switch.
void check_compute_prefix(const std::vector<uint32_t> &words, bool shortened) {
    unsigned vfd = 0, vpc = 0, sp_mode = 0, cs_inv = 0;
    for (const auto &[reg, val] : reg_writes(words)) {
        if (reg >= 0xa012 && reg <= 0xa08e && (reg - 0xa012) % 4 == 0) ++vfd;
        if (reg == 0x9315) ++vpc; // A8XX_VPC_ATTR_BUF_GMEM_BASE
        if (reg == 0xab00) ++sp_mode;
        if (reg == 0xa9c0 && val == 1u) ++cs_inv;
    }
    CHECK(vfd == (shortened ? 0u : 32u) && vpc == (shortened ? 0u : 1u),
          "compute prefix: short=%u, vertex sizes=%u, VPC=%u", shortened, vfd, vpc);
    CHECK(sp_mode && cs_inv, "compute prefix lost SP mode or CS descriptor invalidation");
    unsigned waits = 0, invalidates = 0;
    for (const auto &op : decode_pkt7(words)) {
        if (op.opcode == CP_EXEC_CS) break;
        waits += op.opcode == CP_WAIT_FOR_IDLE;
        invalidates += op.opcode == CP_EVENT_WRITE7 && op.event == CACHE_INVALIDATE7;
    }
    CHECK(waits >= 2 && invalidates, "compute prefix lost entry waits or UCHE invalidate");
}

// Apart from the samples and their tail ordering, even the wait and cache
// packets between consecutive dispatches must stay byte-for-byte identical.
void test_profile(const std::vector<uint8_t> &batch) {
    auto cfg = live_cfg(NM_ADRENO829_CHIP_ID);
    std::vector<uint32_t> plain;
    CHECK(emit(cfg.chip_id, true, batch, &plain) == NM_EMIT_OK, "plain A829 batch");
    const char *shorten = std::getenv("NM_A829_CS_PREAMBLE");
    check_compute_prefix(plain, shorten && *shorten == '1');
    constexpr uint64_t va = 0x123456780ULL;
    NmPm4SegmentedResult r{};
    auto profile = [&](uint64_t dst) {
        return nm_pm4_a8xx_emit_batch_inprocess_borrowed_profiled(
            batch.data(), batch.size(), kAsGen, &cfg, nullptr, dst, &r);
    };
    CHECK(profile(va + 4) == NM_EMIT_ERR_INVALID_ARGUMENT, "misaligned sample");
    CHECK(profile(va) == NM_EMIT_OK && r.word_count, "profiled A829 batch");
    if (!r.word_count) return;
    std::vector<uint32_t> words(r.words, r.words + r.word_count);
    nm_pm4_a8xx_release_borrowed();
    const uint32_t counter = 0x8e7 | CP_REG_TO_MEM_0_CNT(2) | CP_REG_TO_MEM_0_IS_64B;
    const uint32_t start[] = {pm4_pkt7_hdr(CP_REG_TO_MEM, 3), counter, uint32_t(va), uint32_t(va >> 32)};
    const uint32_t tail[] = {pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0), pm4_pkt7_hdr(CP_BARRIER, 1), 1,
        pm4_pkt7_hdr(CP_REG_TO_MEM, 3), counter, uint32_t(va + 8), uint32_t(va >> 32),
        pm4_pkt7_hdr(CP_WAIT_MEM_WRITES, 0)};
    const auto first = std::search(words.begin(), words.end(), std::begin(start), std::end(start));
    std::printf("A829 first timestamp after %zu dwords\n", size_t(first - words.begin()));
    CHECK(first != words.end() && first < std::find(words.begin(), words.end(), pm4_pkt7_hdr(CP_EXEC_CS, 4)),
          "AON before work");
    CHECK(words.size() == plain.size() + 11 && words.size() >= 8 &&
          std::equal(std::begin(tail), std::end(tail), words.end() - 8), "AON after final WFI");
    if (first != words.end() && words.size() >= 11) {
        words.erase(first, first + 4);
        words.resize(words.size() - 7);
        CHECK(words == plain, "level 1 changed the work or waits");
    }
}

void test_exact(const std::vector<uint8_t> &batch, uint64_t indirect) {
    auto cfg = live_cfg(NM_ADRENO829_CHIP_ID);
    constexpr uint64_t va = 0x1ffffffd0ULL;
    NmPm4SegmentedResult r{};
    auto emit_exact = [&](unsigned n) {
        return nm_pm4_a8xx_emit_batch_inprocess_borrowed_exact(
            batch.data(), batch.size(), kAsGen, &cfg, nullptr, va, n, &r);
    };
    CHECK(emit_exact(1) == NM_EMIT_ERR_BOUNDS_OVERFLOW, "exact profile overran scratch");
    CHECK(emit_exact(3) == NM_EMIT_OK && r.word_count, "exact A829 stream");
    if (!r.word_count) return;
    std::vector<uint32_t> words(r.words, r.words + r.word_count);
    nm_pm4_a8xx_release_borrowed();
    const auto *w = words.data();
    const uint32_t counter = 0x8e7 | CP_REG_TO_MEM_0_CNT(2) | CP_REG_TO_MEM_0_IS_64B;
    auto addr = [&](size_t i) { return w[i] | (uint64_t(w[i+1]) << 32); };
    unsigned execs = 0, copies = 0, reads = 0;
    for (size_t i = 0; i < words.size();) {
        const bool pkt7 = (w[i] >> 28) == 7;
        const uint32_t op = pkt7 ? (w[i] >> 16) & 0x7f : UINT32_MAX;
        if (op == CP_REG_TO_MEM) ++reads;
        if (op == CP_MEM_TO_MEM && i + 5 < words.size()) {
            CHECK(addr(i+2) == va + 16 + 2*32 + 16 + copies*4 && addr(i+4) == indirect + copies*4,
                  "indirect group counts must be sampled from the dispatch argument");
            ++copies;
        }
        if ((op == CP_EXEC_CS || op == CP_EXEC_CS_INDIRECT) && i >= 7 && i + 11 < words.size()) {
            const uint64_t sample = va + 16 + execs*32;
            CHECK(w[i-4] == pm4_pkt7_hdr(CP_REG_TO_MEM, 3) && w[i-3] == counter && addr(i-2) == sample,
                  "missing dispatch start %u", execs);
            CHECK(w[i+5] == pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0) && w[i+6] == pm4_pkt7_hdr(CP_BARRIER, 1) &&
                  w[i+7] == 1 && w[i+8] == pm4_pkt7_hdr(CP_REG_TO_MEM, 3) && w[i+9] == counter &&
                  addr(i+10) == sample + 8, "missing dispatch end %u", execs);
            ++execs;
        }
        i += 1 + (w[i] & (pkt7 ? 0x7fffu : 0x7fu));
    }
    CHECK(reads == 8 && execs == 3 && copies == 3, "exact packet counts %u/%u/%u", reads, execs, copies);
}

void test_gen8_bindless_invalidation() {
    constexpr uint32_t kA830 = NM_ADRENO830_CHIP_ID;
    constexpr uint32_t kRegSpUpdateCntlA8xx = 0xab1fu;
    constexpr uint32_t kRegSpGfxBindlessInv = 0xab08u;
    constexpr uint32_t kRegSpCsBindlessInv = 0xa9c0u;
    constexpr uint64_t kBl0Va = 0x000000011B000000ULL;
    constexpr uint64_t kBl1Va = 0x000000011B010000ULL;
    constexpr uint64_t kBl2Va = 0x000000011B020000ULL;
    constexpr uint64_t kCsVa = 0x0000000118300000ULL;

    // 1. Graphics bindless invalidation across 2 draws with slot updates.
    {
        Pipe p = blend_pipe();
        const uint32_t w = 256u, h = 256u, stride = w * 4u;
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_TEXTURE_2D, kColorVa, static_cast<uint64_t>(stride) * h, NM_FMT_BGRA8_UNORM, w, h, stride),
            make_res(2, NM_RES_SHADER_BINARY, kVsVa, 4096),
            make_res(3, NM_RES_SHADER_BINARY, kFsVa, 4096),
            make_res(4, NM_RES_BUFFER, kBl0Va, 4096),
            make_res(5, NM_RES_BUFFER, kBl1Va, 4096),
            make_res(6, NM_RES_BUFFER, kBl2Va, 4096),
        };
        std::vector<uint8_t> payload;
        auto push = [&](const void *v, size_t n) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(payload.size());
            payload.resize(off + n);
            std::memcpy(payload.data() + off, v, n);
            return off;
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.colors[0].sample_count = 1;
        rp.render_width = w;
        rp.render_height = h;
        rp.colors[0].va = kColorVa;
        rp.colors[0].size_bytes = static_cast<uint64_t>(stride) * h;
        rp.colors[0].width = w;
        rp.colors[0].height = h;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].array_pitch_bytes = static_cast<uint64_t>(stride) * h;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        const uint32_t rp_off = push(&rp, sizeof(rp));
        const uint32_t pipe_off = push(&p.pl, sizeof(p.pl));
        push(&p.mrt, sizeof(p.mrt));
        push(&p.link, sizeof(p.link));
        push(&p.ext2, sizeof(p.ext2));
        const uint32_t pipe_bytes = static_cast<uint32_t>(payload.size()) - pipe_off;

        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BEGIN_PASS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 0;
            c.resource_count = 1;
            c.payload_offset = rp_off;
            c.payload_bytes = sizeof(rp);
            c.inline_args[0] = 1;
            c.inline_args[1] = 1;
            cmds.push_back(c);
            rels.push_back(NmRelocEntry{0, 0, 0, kColorVa, 2, 0});
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 1;
            c.resource_count = 2;
            c.payload_offset = pipe_off;
            c.payload_bytes = pipe_bytes;
            const uint32_t ci = static_cast<uint32_t>(cmds.size());
            cmds.push_back(c);
            rels.push_back(NmRelocEntry{ci, 1, 0, kVsVa, 4, 0});
            rels.push_back(NmRelocEntry{ci, 2, 0, kFsVa, 4, 0});
        }
        auto add_bl = [&](uint32_t slot, uint64_t va, uint32_t res_idx) {
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = res_idx;
            c.resource_count = 1;
            c.inline_args[0] = slot;
            c.inline_args[1] = va;
            const uint32_t ci = static_cast<uint32_t>(cmds.size());
            cmds.push_back(c);
            rels.push_back(NmRelocEntry{ci, res_idx, 0, va, 1, 0});
        };
        auto add_draw = [&]() {
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_PRIMITIVES;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.inline_args[0] = NM_PRIM_TRIANGLE_STRIP;
            c.inline_args[1] = 0ULL | (4ULL << 32);
            c.inline_args[2] = 1ULL;
            cmds.push_back(c);
        };
        add_bl(0u, kBl0Va, 3u);
        add_bl(1u, kBl1Va, 4u);
        add_draw();
        add_bl(1u, kBl2Va, 5u);
        add_draw();
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_END_PASS;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.pass_id = 1;
            c.inline_args[0] = 1;
            cmds.push_back(c);
        }

        const std::vector<uint8_t> batch = build_batch(cmds, ress, rels, payload);
        NmPm4EmitConfig cfg = live_cfg(kA830);
        NmPm4SegmentedResult res{};
        const NmEmitStatus st = nm_pm4_a8xx_emit_batch_inprocess_borrowed(batch.data(), batch.size(), kAsGen, &cfg, &res);
        CHECK(st == NM_EMIT_OK && res.word_count > 0u, "Gen8 gfx bindless emit failed rc=%d [%s]",
              static_cast<int>(st), nm_pm4_a8xx_last_error_detail());
        std::vector<uint32_t> all_words(res.words, res.words + res.word_count);
        if (res.ib2_words && res.ib2_word_count > 0u) {
            all_words.insert(all_words.end(), res.ib2_words, res.ib2_words + res.ib2_word_count);
        }
        nm_pm4_a8xx_release_borrowed();

        unsigned gfx_inv_ones = 0u, cs_inv_ones = 0u, zero_sp_upd = 0u;
        for (const auto &[reg, val] : reg_writes(all_words)) {
            if (reg == kRegSpGfxBindlessInv && val == 1u) ++gfx_inv_ones;
            if (reg == kRegSpCsBindlessInv && val == 1u) ++cs_inv_ones;
            if (reg == kRegSpUpdateCntlA8xx && val == 0u) ++zero_sp_upd;
        }
        CHECK(gfx_inv_ones >= 3u && cs_inv_ones >= 1u && zero_sp_upd == 0u,
              "Gen8 gfx bindless invalidation mismatch (gfx_inv=%u cs_inv=%u zero_sp_upd=%u)",
              gfx_inv_ones, cs_inv_ones, zero_sp_upd);
    }

    // 2. Compute bindless invalidation on NM_CMD_DISPATCH_COMPUTE.
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, kCsVa, 4096),
            make_res(2, NM_RES_BUFFER, kBl0Va, 4096),
        };
        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
            c.resource_start = 0;
            c.resource_count = 1;
            c.inline_args[0] = kCsVa;
            c.inline_args[1] = 8;
            c.inline_args[2] = 8;
            c.inline_args[3] = 0;
            c.inline_args[4] = 2;
            cmds.push_back(c);
            rels.push_back(NmRelocEntry{0, 0, 0, kCsVa, 4, 0});
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_DISPATCH_COMPUTE;
            c.resource_start = 1;
            c.resource_count = 1;
            c.inline_args[0] = 1ULL | (1ULL << 32);
            c.inline_args[1] = 1ULL;
            c.inline_args[2] = 1ULL | (1ULL << 32);
            c.inline_args[3] = 1ULL;
            c.inline_args[4] = kBl0Va;
            cmds.push_back(c);
            rels.push_back(NmRelocEntry{1, 1, 0, kBl0Va, 1, 0});
        }
        cmds.push_back(cmds.back());
        rels.push_back(NmRelocEntry{2, 1, 0, kBl0Va, 1, 0});
        test_profile(build_batch(cmds, ress, rels, {}));
        // A late blit disqualifies the *entire* IB, even after two dispatches.
        NmCommandRecord fill{};
        fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        fill.resource_start = 1;
        fill.resource_count = 1;
        fill.inline_args[0] = kBl0Va;
        fill.inline_args[1] = 64;
        cmds.push_back(fill);
        rels.push_back(NmRelocEntry{3, 1, 0, kBl0Va, 2, 0});
        std::vector<uint32_t> mixed;
        CHECK(emit(NM_ADRENO829_CHIP_ID, true, build_batch(cmds, ress, rels, {}), &mixed) == NM_EMIT_OK, "mixed CS/blit");
        check_compute_prefix(mixed, false);
        cmds.pop_back();
        rels.pop_back();
        NmCommandRecord indirect{};
        indirect.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
        indirect.resource_start = 1;
        indirect.resource_count = 1;
        indirect.inline_args[0] = kBl0Va;
        indirect.inline_args[1] = 4 | (2ULL << 32);
        indirect.inline_args[2] = 1 | (0xfcULL << 32);
        cmds.push_back(indirect);
        rels.push_back(NmRelocEntry{3, 1, 0, kBl0Va, 1, 0});
        test_exact(build_batch(cmds, ress, rels, {}), kBl0Va);
        cmds.pop_back();
        rels.pop_back();
        cmds.pop_back();
        rels.pop_back();
        const std::vector<uint8_t> batch = build_batch(cmds, ress, rels, {});
        NmPm4EmitConfig cfg = live_cfg(kA830);
        NmPm4SegmentedResult res{};
        const NmEmitStatus st = nm_pm4_a8xx_emit_batch_inprocess_borrowed(batch.data(), batch.size(), kAsGen, &cfg, &res);
        CHECK(st == NM_EMIT_OK && res.word_count > 0u, "Gen8 cs bindless emit failed rc=%d [%s]",
              static_cast<int>(st), nm_pm4_a8xx_last_error_detail());
        std::vector<uint32_t> ib1(res.words, res.words + res.word_count);
        nm_pm4_a8xx_release_borrowed();

        check_compute_prefix(ib1, false); // A830 stays on the original path
        unsigned cs_inv_ones = 0u, zero_sp_upd = 0u;
        for (const auto &[reg, val] : reg_writes(ib1)) {
            if (reg == kRegSpCsBindlessInv && val == 1u) ++cs_inv_ones;
            if (reg == kRegSpUpdateCntlA8xx && val == 0u) ++zero_sp_upd;
        }
        CHECK(cs_inv_ones >= 2u && zero_sp_upd == 0u,
              "Gen8 cs bindless invalidation mismatch (cs_inv=%u zero_sp_upd=%u)", cs_inv_ones, zero_sp_upd);
    }
    std::printf("PASS: Gen8 SP_GFX_BINDLESS_INVALIDATE (0xab08) and SP_CS_BINDLESS_INVALIDATE (0xa9c0)\n");
}

} // namespace

int main(int argc, char **argv) {
    static const char *const kModes[] = {"on",       "off",          "comp-off",  "lrz-off", "clear-off", "clip-off",
                                         "fsync-on", "fsync-refused", "fsync-off", "fbd-off", "fbd-all",   "fbd-spm",
                                         "first-off", "first-2",     "vsc-on"};
    if (argc == 2 && std::strcmp(argv[1], "cs-preamble") == 0) {
        test_gen8_bindless_invalidation();
        return g_fail ? 1 : 0;
    }
    bool known = false;
    for (const char *m : kModes) known = known || (argc >= 2 && std::strcmp(argv[1], m) == 0);
    if (argc < 2 || argc > 3 || !known) {
        std::fprintf(stderr,
                     "usage: %s on|off|comp-off|lrz-off|clear-off|clip-off|fsync-on|fsync-refused|fsync-off|fbd-off|"
                     "fbd-all|fbd-spm|first-off|first-2|vsc-on [batch-dir]\n",
                     argv[0]);
        return 2;
    }
    const bool vsc_on = std::strcmp(argv[1], "vsc-on") == 0;
    if (vsc_on) {
        test_a830_vsc_binning_correctness(true);
        test_gen8_bindless_invalidation();
        if (g_fail) {
            std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
            return 1;
        }
        return 0;
    }
    // iceland NMPERF (0041). first-off: the caller has set only NATIVE_METAL_A840_SYSMEM_FIRST=0 (every other test
    // as "on", the stream before 0041); first-2: only NATIVE_METAL_A840_SYSMEM_FIRST=2 (the pass-mode table and the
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
    // iceland I76S (0046): FastSync is built in; "off" (NATIVE_METAL_DISABLE_FAST_SYNC=1 among the off switches),
    // fsync-refused and fsync-off set the off switch.
    const bool fsync = !(std::strcmp(argv[1], "off") == 0 || fsync_refused || fsync_off);
    (void)fsync_on;
    test_pass_mode_rules(on, comp_off, sf_mode, argc == 3 ? argv[2] : nullptr);
    test_sysmem_first(sf_mode);
    test_fast_sync(fsync);
    test_stencil_state();
    test_packed_msaa_clear();
    test_msaa_depth_stencil_resolve();
    test_a830_vsc_binning_correctness(false);
    test_gen8_bindless_invalidation();
    test_lrz((on || comp_off) && !lrz_off);
    test_clear_area(on || comp_off, (on || comp_off) && !clear_off);
    test_gmem_scissor_clip((on || comp_off) && !clip_off);
    const uint32_t fbd_mode = fbd_off ? 0u : fbd_all ? 2u : 1u;
    test_fb_fetch_drain(fbd_mode, fbd_spm);
    if (fbd_mode == 1u && !fbd_spm) {
        test_targets_pass();
        test_path_order();
    }
    if (g_fail) {
        std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: Gen8 stencil state on both routes and A830 packed 2x/4x depth/stencil clears\n");
    std::printf("PASS: A840 framebuffer-fetch drain %s: %s%s\n", argv[1],
                fbd_mode == 0u   ? "no draw is drained (NATIVE_METAL_FB_FETCH_DRAIN=0, the stream before 0038)"
                : fbd_mode == 2u ? "every draw of an A840 sysmem pass with a reading pipeline is drained"
                                 : "each A840 sysmem draw of a reading pipeline is drained, no other",
                fbd_spm ? "; sysmem feedback passes use FLUSH_PER_OVERLAP"
                        : "; GMEM and plain passes never; A830 sysmem FBF passes now drain like the A840; "
                          "FLUSH_PER_OVERLAP_AND_OVERWRITE kept");
    std::printf("PASS: A840 sysmem-first %s: %s\n", argv[1],
                sf_mode == 1u ? "unscissored A840 passes no other rule takes go to sysmem (large, depth, 5-draw), "
                                "scissored ones keep GMEM and are counted; fetch passes and the A830 keep GMEM"
                              : "off: no pass is taken by it (NATIVE_METAL_A840_SYSMEM_FIRST=0, the stream before 0041)");
    std::printf("PASS: GMEM scissor clip %s: %s\n", argv[1],
                ((on || comp_off) && !clip_off) ? "a corner-scissored A840 GMEM pass replays fewer tiles"
                                                : "every GMEM pass replays every tile");
    std::printf("PASS: A840 sysmem clear extent %s: %s\n", argv[1],
                ((on || comp_off) && !clear_off)
                    ? "A840 sysmem passes clear the render area only (pass_fusion_matrix model: 0 wrong, 0 halo); "
                      "the A740 clears the whole target; the A830 clips like the A840"
                    : "every sysmem pass clears the whole target (the upstream stream)");
    std::printf("PASS: A840 pass-mode rules %s: %s; FastSync: %s; LRZ: %s\n", argv[1],
                on ? "unscissored UBWC colour passes go to sysmem by the compositor rule, unscissored small few-draw "
                     "passes by the small-pass rule, both counted; the other unscissored A840 passes by sysmem-first "
                     "unless it is off; scissored and A740 passes keep GMEM; A830 FBF passes go to sysmem"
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
