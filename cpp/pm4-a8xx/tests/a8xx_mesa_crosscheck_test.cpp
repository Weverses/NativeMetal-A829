// SPDX-License-Identifier: MIT
// Every per-chip number of the A8XX emitter against Mesa itself (mesa_chip_reference.cc: the pinned tree's device table,
// fd6_calc_gmem_cache_offsets and fdl6_lrz_layout_init<A8XX>), for the A829, A830 and A840:
//   1. the chip row and both CCU / VPC carve-outs (nm::a8xx_chip_params, nm::a8xx_ccu_config);
//   2. the carve-out registers a sysmem pass and a GMEM pass really emit;
//   3. the LRZ image registers a depth pass really emits, over many target sizes;
//   4. the GMEM tile plan: aligned as the chip asks, inside its tile maximum and its usable GMEM, covering the target.
// The stream helpers are those of a8xx_perf_rules_test.cpp, included with its main renamed.
#define main a8xx_perf_rules_main
#include "a8xx_perf_rules_test.cpp"
#undef main

#include "mesa_chip_reference.h"
#include "pm4_a740/gmem_a740.h"
#include "pm4_a740/pm4_chip.hpp"

// The A8XX instance of the planner (a8xx_instance.h renames it).
extern "C" NmEmitStatus nm_a8xx_plan_gmem_tiles_mrt_for_chip(uint32_t chip_id, const NmRenderPassBeginPayload *rp,
                                                             const NmRenderPassAttachmentDesc *resolve_colors,
                                                             uint32_t resolve_mask, NmA740GmemTilePlan *out_plan);

namespace {

struct Chip {
    const char *name;
    uint32_t id;
};
const Chip kChips[] = {{"A829", NM_ADRENO829_CHIP_ID}, {"A830", NM_ADRENO830_CHIP_ID_KGSL}, {"A840", NM_ADRENO840_CHIP_ID}};

// Mesa's table lists the A840 under its fuse-id wildcard only; fd_dev_info_raw matches 0x44050a31 to it.
void check_ccu(const char *name, const char *mode, const nm::A8xxCcuConfig &c, const MesaCcu &m) {
    CHECK(c.vpc_attr_buf_size == m.vpc_attr_size && c.vpc_attr_buf_offset == m.vpc_attr_offset &&
              c.vpc_pos_buf_size == m.vpc_pos_size && c.vpc_pos_buf_offset == m.vpc_pos_offset &&
              c.vpc_bv_pos_buf_size == m.vpc_bv_pos_size && c.vpc_bv_pos_buf_offset == m.vpc_bv_pos_offset,
          "%s %s VPC: attr %u@0x%x pos %u@0x%x bv_pos %u@0x%x; Mesa %u@0x%x %u@0x%x %u@0x%x", name, mode,
          c.vpc_attr_buf_size, c.vpc_attr_buf_offset, c.vpc_pos_buf_size, c.vpc_pos_buf_offset, c.vpc_bv_pos_buf_size,
          c.vpc_bv_pos_buf_offset, m.vpc_attr_size, m.vpc_attr_offset, m.vpc_pos_size, m.vpc_pos_offset,
          m.vpc_bv_pos_size, m.vpc_bv_pos_offset);
    CHECK(c.color_cache_fraction == m.color_fraction && c.color_ccu_offset == m.color_offset &&
              c.depth_cache_fraction == m.depth_fraction && c.depth_ccu_offset == m.depth_offset,
          "%s %s CCU: color %u@0x%x depth %u@0x%x; Mesa %u@0x%x %u@0x%x", name, mode, c.color_cache_fraction,
          c.color_ccu_offset, c.depth_cache_fraction, c.depth_ccu_offset, m.color_fraction, m.color_offset,
          m.depth_fraction, m.depth_offset);
}

void test_chip_numbers() {
    for (const Chip &k : kChips) {
        MesaChip m{};
        CHECK(mesa_chip(k.id, &m) == 1, "%s: Mesa knows 0x%08x", k.name, k.id);
        const nm::A8xxChipParams p = nm::a8xx_chip_params(k.id);
        CHECK(p.gmem_bytes == m.gmem_bytes && p.num_ccu == m.num_ccu && p.num_slices == m.num_slices,
              "%s: GMEM %u ccu %u slices %u; Mesa %u %u %u", k.name, p.gmem_bytes, p.num_ccu, p.num_slices,
              m.gmem_bytes, m.num_ccu, m.num_slices);
        CHECK(p.tile_align_w == m.tile_align_w && p.tile_align_h == m.tile_align_h && p.tile_max_w == m.tile_max_w &&
                  p.tile_max_h == m.tile_max_h,
              "%s: tile align %ux%u max %ux%u; Mesa %ux%u %ux%u", k.name, p.tile_align_w, p.tile_align_h, p.tile_max_w,
              p.tile_max_h, m.tile_align_w, m.tile_align_h, m.tile_max_w, m.tile_max_h);
        CHECK(p.gen2 == (m.reg_size_vec4 == 128u) && p.gen2 == (nm_chip_is_a8xx_gen2(k.id) != 0) &&
                  p.gen2 == (m.has_fs_tex_prefetch == 0u),
              "%s: generation (gen2=%d, Mesa reg_size_vec4=%u prefetch=%u)", k.name, p.gen2, m.reg_size_vec4,
              m.has_fs_tex_prefetch);
        const nm::A8xxCcuConfig g = nm::a8xx_ccu_config(k.id, true), s = nm::a8xx_ccu_config(k.id, false);
        check_ccu(k.name, "GMEM", g, m.gmem);
        check_ccu(k.name, "sysmem", s, m.sysmem);
        CHECK(g.usable_gmem_bytes == m.usable_gmem_bytes, "%s: usable GMEM %u, Mesa %u", k.name, g.usable_gmem_bytes,
              m.usable_gmem_bytes);
        CHECK(m.fibers_per_sp == 4096u, "%s: fibers per SP %u (the front end's private-memory share)", k.name,
              m.fibers_per_sp);
        std::printf("%-5s GMEM %5u KiB, usable %5u KiB; %u CCU, %u slices, tile align %ux%u\n", k.name,
                    m.gmem_bytes >> 10, m.usable_gmem_bytes >> 10, m.num_ccu, m.num_slices, m.tile_align_w,
                    m.tile_align_h);
    }
}

void test_emitted_carveout() {
    for (const Chip &k : kChips) {
        MesaChip m{};
        if (!mesa_chip(k.id, &m)) continue;
        for (const bool gmem : {false, true}) {
            // Five scissored draws: no early sysmem rule of either generation takes a GMEM pass of this shape on the
            // A829 / A840 (mode 1 leaves scissored passes alone); the A830 takes it, so its GMEM leg is skipped.
            if (gmem && !nm_chip_is_a8xx_gen2(k.id)) continue;
            const Pass p{gmem ? NM_RENDER_MODE_GMEM : NM_RENDER_MODE_SYSMEM, 1024, 768, 5, NM_LOAD_ACTION_LOAD};
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(k.id, true, make_batch(p, true), &words);
            CHECK(st == NM_EMIT_OK, "%s %s: emit rc=%d [%s]", k.name, gmem ? "GMEM" : "sysmem", static_cast<int>(st),
                  nm_pm4_a8xx_last_error_detail());
            const MesaCcu &c = gmem ? m.gmem : m.sysmem;
            const auto regs = reg_writes(words);
            // The buffer sizes appear as raw values in registers of their own; find them written at least once.
            unsigned attr = 0, pos = 0, bv = 0;
            for (const auto &r : regs) {
                attr += r.second == c.vpc_attr_size;
                pos += r.second == c.vpc_pos_size;
                bv += r.second == c.vpc_bv_pos_size;
            }
            CHECK(attr >= 2u && pos >= 2u && bv >= 2u, "%s %s: VPC buffer sizes in the stream (attr %u, pos %u, bv_pos %u)",
                  k.name, gmem ? "GMEM" : "sysmem", attr, pos, bv);
        }
    }
}

void test_lrz_image() {
    const uint32_t sizes[][2] = {{1680, 2520}, {2520, 1680}, {1024, 768}, {1008, 600}, {128, 128},  {129, 129},
                                 {127, 1},     {840, 1260},  {2048, 2048}, {640, 360}, {1920, 1080}, {3392, 2400}};
    unsigned done = 0;
    for (const Chip &k : kChips) {
        for (const auto &wh : sizes) {
            MesaLrz m{};
            CHECK(mesa_lrz(k.id, wh[0], wh[1], &m) == 1, "%s: Mesa LRZ layout", k.name);
            LrzScratch lrz(4u << 20);
            // The linear colour target needs a 64-byte row pitch: its width is padded, the render area is not, and the
            // LRZ image is laid out for the render area.
            Pass p{NM_RENDER_MODE_SYSMEM, wh[0], wh[1], 3, NM_LOAD_ACTION_CLEAR, false, true};
            p.tw = (wh[0] + 15u) & ~15u;
            p.th = wh[1];
            const int failed_before = g_fail;
            std::vector<uint32_t> words;
            const NmEmitStatus st = emit(k.id, true, make_batch(p), &words, &lrz);
            CHECK(st == NM_EMIT_OK, "%s %ux%u: emit rc=%d [%s]", k.name, wh[0], wh[1], static_cast<int>(st),
                  nm_pm4_a8xx_last_error_detail());
            const LrzStream s(words);
            // GRAS_LRZ_BUFFER_PITCH: PITCH in 64-byte units (two bytes per LRZ tile), ARRAY_PITCH in 256-byte units.
            const uint32_t pitch_reg = (m.pitch * 2u) / 64u | (m.layer_size / 256u) << 10;
            CHECK(s.has_image(kLrzVa, pitch_reg, m.slice_pitch, m.layer_size),
                  "%s %ux%u: pitch reg 0x%08x slice %u layer %u fc 0x%x; Mesa 0x%08x %u %u 0x%x", k.name, wh[0], wh[1],
                  s.last(kRegLrzPitch), s.last(kRegLrzSlicePitch), s.last(kRegLrzCbCntl), s.last(kRegLrzFcBase), pitch_reg,
                  m.slice_pitch, m.layer_size, static_cast<uint32_t>(kLrzVa + m.fc_offset));
            CHECK(m.fc_offset == 2u * m.layer_size, "%s %ux%u: fast-clear block after two images", k.name, wh[0], wh[1]);
            // All of Mesa's LRZ allocation fits the tracker slot the emitter was given.
            CHECK(m.total_size <= lrz.tracker.slot_bytes, "%s %ux%u: LRZ needs %u of a %u-byte slot", k.name, wh[0], wh[1],
                  m.total_size, lrz.tracker.slot_bytes);
            if (g_fail == failed_before) ++done;
        }
    }
    std::printf("LRZ: %u of %zu chip / size pairs equal Mesa's image\n", done,
                (sizeof(kChips) / sizeof(kChips[0])) * (sizeof(sizes) / sizeof(sizes[0])));
}

void test_tile_plans() {
    const uint32_t sizes[][2] = {{1680, 2520}, {2520, 1680}, {840, 1260}, {1280, 720}, {64, 64}, {65, 33}, {3392, 2400}};
    const struct {
        const char *name;
        uint16_t fmt;
        uint32_t cpp;
        bool depth;
    } kinds[] = {{"BGRA8", NM_FMT_BGRA8_UNORM, 4, false}, {"RGBA16F", NM_FMT_RGBA16_FLOAT, 8, false},
                 {"BGRA8+D32", NM_FMT_BGRA8_UNORM, 4, true}, {"R8", NM_FMT_R8_UNORM, 1, false}};
    for (const Chip &k : kChips) {
        MesaChip m{};
        if (!mesa_chip(k.id, &m)) continue;
        for (const auto &wh : sizes) {
            for (const auto &f : kinds) {
                NmRenderPassBeginPayload rp{};
                rp.render_mode = NM_RENDER_MODE_GMEM;
                rp.color_count = 1;
                rp.sample_count = 1;
                rp.render_width = wh[0];
                rp.render_height = wh[1];
                auto att = [&](NmRenderPassAttachmentDesc &a, uint16_t fmt, uint32_t cpp, uint64_t va) {
                    a.va = va;
                    a.width = (wh[0] + 63u) & ~63u;
                    a.height = (wh[1] + 63u) & ~63u;
                    a.stride_bytes = ((a.width * cpp) + 255u) & ~255u;
                    a.size_bytes = uint64_t(a.stride_bytes) * a.height;
                    a.array_pitch_bytes = a.size_bytes;
                    a.pixel_format = fmt;
                    a.layout = NM_LAYOUT_LINEAR;
                    a.load_action = NM_LOAD_ACTION_LOAD;
                    a.store_action = NM_STORE_ACTION_STORE;
                };
                att(rp.colors[0], f.fmt, f.cpp, kColorVa);
                uint32_t bytes_px = f.cpp;
                if (f.depth) {
                    rp.has_depth_stencil = 1;
                    NmA740Tiled63Layout dl{};
                    CHECK(nm_a740_compute_tiled63_layout(rp.colors[0].width, rp.colors[0].height, NM_FMT_DEPTH32_FLOAT, 1, 1,
                                                         &dl) == NM_EMIT_OK, "depth layout");
                    att(rp.depth_stencil, NM_FMT_DEPTH32_FLOAT, 4, kDepthVa);
                    rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
                    rp.depth_stencil.stride_bytes = dl.pixel_pitch;
                    rp.depth_stencil.size_bytes = dl.total_bo_bytes;
                    rp.depth_stencil.array_pitch_bytes = dl.layer_size;
                    bytes_px += 4u;
                }
                NmA740GmemTilePlan plan{};
                const NmEmitStatus st = nm_a8xx_plan_gmem_tiles_mrt_for_chip(k.id, &rp, nullptr, 0u, &plan);
                CHECK(st == NM_EMIT_OK, "%s %s %ux%u: plan rc=%d", k.name, f.name, wh[0], wh[1], static_cast<int>(st));
                if (st != NM_EMIT_OK) continue;
                CHECK(plan.bin_w % m.tile_align_w == 0u && plan.bin_h % m.tile_align_h == 0u && plan.bin_w <= m.tile_max_w &&
                          plan.bin_h <= m.tile_max_h,
                      "%s %s %ux%u: bin %ux%u against align %ux%u max %ux%u", k.name, f.name, wh[0], wh[1], plan.bin_w,
                      plan.bin_h, m.tile_align_w, m.tile_align_h, m.tile_max_w, m.tile_max_h);
                CHECK(plan.gmem_bytes_used <= m.usable_gmem_bytes &&
                          uint64_t(plan.bin_w) * plan.bin_h * bytes_px <= m.usable_gmem_bytes,
                      "%s %s %ux%u: bin %ux%u uses %u of %u bytes", k.name, f.name, wh[0], wh[1], plan.bin_w, plan.bin_h,
                      plan.gmem_bytes_used, m.usable_gmem_bytes);
                CHECK(plan.tile_count_x * plan.bin_w >= wh[0] && plan.tile_count_y * plan.bin_h >= wh[1],
                      "%s %s %ux%u: tiles cover the target", k.name, f.name, wh[0], wh[1]);
                if (wh[0] == 1680u || (wh[0] == 1280u && f.cpp == 4u && !f.depth)) {
                    std::printf("%-5s %-10s %4ux%-4u %3u tiles of %ux%u\n", k.name, f.name, wh[0], wh[1], plan.total_tiles,
                                plan.bin_w, plan.bin_h);
                }
            }
        }
    }
}

} // namespace

int main() {
    test_chip_numbers();
    test_emitted_carveout();
    test_lrz_image();
    test_tile_plans();
    if (g_fail) {
        std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: A829 / A830 / A840 numbers, carve-out, LRZ image and tile plans equal Mesa's\n");
    return 0;
}
