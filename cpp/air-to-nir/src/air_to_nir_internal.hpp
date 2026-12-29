// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include "air_to_nir/air_to_nir.hpp"

#ifdef NM_AIR_HAS_MESA
/* Match Mesa 1b7dfc3d56f4 release build ABI exactly (prevent PACKED/ENUM_PACKED struct drift!). */
#ifndef HAVE_FUNC_ATTRIBUTE_PACKED
#define HAVE_FUNC_ATTRIBUTE_PACKED 1
#endif
#ifndef MESA_DEBUG
#define MESA_DEBUG 0
#endif
#ifndef UTIL_ARCH_LITTLE_ENDIAN
#define UTIL_ARCH_LITTLE_ENDIAN 1
#endif
#ifndef UTIL_ARCH_BIG_ENDIAN
#define UTIL_ARCH_BIG_ENDIAN 0
#endif
#ifndef HAVE_PTHREAD
#define HAVE_PTHREAD 1
#endif
#ifndef HAVE_TIMESPEC_GET
#define HAVE_TIMESPEC_GET 1
#endif
#ifndef HAVE_STRUCT_TIMESPEC
#define HAVE_STRUCT_TIMESPEC 1
#endif
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_format_convert.h"
#include "freedreno/common/freedreno_dev_info.h"
#include "freedreno/ir3/ir3_compiler.h"
#include "freedreno/ir3/ir3_nir.h"
#include "freedreno/ir3/ir3_shader.h"
#include "util/ralloc.h"
static_assert(sizeof(nir_instr_type) == 1, "ENUM_PACKED mismatch with Mesa libnir.a!");
#endif

namespace nm::air {

// The larger set of NIR passes and the emitter of structured branches were tuned on gen7. gen8 has the smaller pipeline that was
// tested on that hardware; NATIVE_METAL_AIR_GEN8_PASSES=1 gives it the larger one to compare (part of the compiler revision).
inline bool gen8_passes_on() {
    static const bool on = []() {
        const char *e = std::getenv("NATIVE_METAL_AIR_GEN8_PASSES");
        return e && e[0] == '1';
    }();
    return on;
}

inline bool fs_select_fold_on() {
    static const bool on = [] {
        const char *e = std::getenv("NM_AIR_FS_SELECT_FOLD");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

// By default only try the shorter live ranges for a proven case map.
// An explicit 0 still suppresses the extra loop compilation.
inline bool fs_loop_pressure_on(bool case_map = false) {
    static const int mode = [] {
        const char *e = std::getenv("NM_AIR_FS_LOOP_PRESSURE");
        if (!e) return -1;
        return e[0] == '1' && !e[1] ? 1 : 0;
    }();
    return mode < 0 ? case_map : mode != 0;
}

inline bool fs_global_addr_on() {
    static const bool on = [] {
        const char *e = std::getenv("NM_AIR_FS_GLOBAL_ADDR");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

inline bool constant_windows_on() {
    static const bool on = [] {
        const char *e = std::getenv("NM_AIR_CONST_WINDOWS");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

inline bool guarded_windows_on() {
    static const bool on = [] {
        const char *e = std::getenv("NM_AIR_GUARDED_WINDOWS");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

inline bool loop_sample_on() {
    static const bool on = [] {
        const char *e = std::getenv("NM_AIR_LOOP_SAMPLE");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}

inline bool half_select_on() {
    static const bool on = [] {
        const char *e = std::getenv("NM_AIR_HALF_SELECT");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

// The compiler revision is process-wide; freeze its scheduling policy too.
// Explicit Mesa experiments must not be replaced by an automatic trial.
inline bool fetch_window_on() {
#ifdef IR3_HAS_NM_FETCH_LIMIT
    static const bool on = [] {
        const char *mode = std::getenv("NM_AIR_FETCH_WINDOW");
        const char *tune = std::getenv("NM_IR3_TUNE");
        return !(mode && mode[0] == '0' && !mode[1]) && !(tune && tune[0]);
    }();
    return on;
#else
    return false;
#endif
}

#ifdef NM_AIR_HAS_MESA
inline bool tuned_passes_on(const struct ir3_compiler *compiler) { return compiler->gen < 8 || gen8_passes_on(); }

struct NirBuildOutput {
    NmAirStatus status = NM_AIR_OK;
    std::string error_detail;
    nir_shader *nir = nullptr;
    LoweredReflectionMeta meta;
};

NirBuildOutput lower_air_to_nir(struct ir3_compiler *compiler,
                                const AirModule &mod,
                                const AirEntryPointMeta &entry,
                                const LoweringOptions &opts);
#endif

} // namespace nm::air
