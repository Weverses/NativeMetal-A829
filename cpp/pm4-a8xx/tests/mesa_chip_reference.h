/* SPDX-License-Identifier: MIT */
/* Plain numbers out of Mesa's device table and layout functions (mesa_chip_reference.cc). */
#pragma once
#include <stdint.h>

struct MesaCcu {
    uint32_t vpc_attr_size, vpc_attr_offset, vpc_pos_size, vpc_pos_offset, vpc_bv_pos_size, vpc_bv_pos_offset;
    uint32_t color_fraction, color_offset, depth_fraction, depth_offset;
};
struct MesaChip {
    uint32_t gmem_bytes, usable_gmem_bytes, num_ccu, num_slices;
    uint32_t tile_align_w, tile_align_h, tile_max_w, tile_max_h;
    uint32_t reg_size_vec4, has_fs_tex_prefetch, fibers_per_sp;
    struct MesaCcu gmem, sysmem;
};
struct MesaLrz {
    uint32_t pitch, slice_pitch, height, layer_size, fc_offset, fc_full_size, total_size;
};

/* 0: Mesa does not know the chip, or it is no A8XX. */
int mesa_chip(uint32_t chip_id, struct MesaChip *out);
int mesa_lrz(uint32_t chip_id, uint32_t w, uint32_t h, struct MesaLrz *out);
