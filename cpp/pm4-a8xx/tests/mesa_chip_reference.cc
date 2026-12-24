// SPDX-License-Identifier: MIT
// Mesa's own answers for a chip, for a8xx_mesa_crosscheck_test.cpp. A translation unit of its own: it sees Mesa's
// headers (the pinned compiler tree) and none of this repository's, so nothing here can agree with the emitter by
// sharing its constants. Links libfreedreno_common.a for the device table.
#include "util/compiler.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "common/freedreno_dev_info.h"
#include "adreno_common.xml.h"
#include "a6xx_enums.xml.h"
#include "common/fd6_gmem_cache.h"
#include "fdl/freedreno_lrz_layout.h"

#include "mesa_chip_reference.h"

static const struct fd_dev_info *info_of(uint32_t chip_id) {
    struct fd_dev_id id = {};
    id.chip_id = chip_id;
    return fd_dev_info_raw(&id);
}

int mesa_chip(uint32_t chip_id, struct MesaChip *out) {
    const struct fd_dev_info *info = info_of(chip_id);
    if (!info || info->chip != 8) return 0;
    *out = {};
    out->gmem_bytes = info->gmem_size;
    out->num_ccu = info->num_ccu;
    out->num_slices = info->num_slices;
    out->tile_align_w = info->tile_align_w;
    out->tile_align_h = info->tile_align_h;
    out->tile_max_w = info->tile_max_w;
    out->tile_max_h = info->tile_max_h;
    out->reg_size_vec4 = info->props.reg_size_vec4;
    out->has_fs_tex_prefetch = info->props.has_fs_tex_prefetch;
    out->fibers_per_sp = info->fibers_per_sp;
    struct fd6_gmem_config cfg[2] = {};
    out->usable_gmem_bytes = fd6_calc_gmem_cache_offsets(info, info->gmem_size, &cfg[0], &cfg[1]);
    for (int i = 0; i < 2; ++i) {
        const struct fd6_gmem_config &c = cfg[i];
        struct MesaCcu &m = i == 0 ? out->gmem : out->sysmem;
        m = {c.vpc_attr_buf_size, c.vpc_attr_buf_offset, c.vpc_pos_buf_size, c.vpc_pos_buf_offset,
             c.vpc_bv_pos_buf_size, c.vpc_bv_pos_buf_offset, c.color_cache_fraction, c.color_ccu_offset,
             c.depth_cache_fraction, c.depth_ccu_offset};
    }
    return 1;
}

int mesa_lrz(uint32_t chip_id, uint32_t w, uint32_t h, struct MesaLrz *out) {
    const struct fd_dev_info *info = info_of(chip_id);
    if (!info || info->chip != 8) return 0;
    struct fdl_layout layout = {};
    layout.width0 = w;
    layout.height0 = h;
    layout.nr_samples = 1;
    struct fdl_lrz_layout lrz = {};
    fdl6_lrz_layout_init<A8XX>(&lrz, &layout, 0, 0, info, 0, 1);
    *out = {lrz.lrz_pitch, lrz.lrz_slice_pitch, lrz.lrz_height, lrz.lrz_layer_size,
            lrz.lrz_fc_offset, lrz.lrz_fc_full_size, lrz.lrz_total_size};
    return 1;
}
