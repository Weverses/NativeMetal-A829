// SPDX-License-Identifier: MIT
// Compile every function of the given Metal libraries for the A829, the A840 and the A830 and compare.
//   - the A829 compiles exactly what the A840 compiles (one generation, a8xx_gen2: same register file, same options),
//     to the same machine code;
//   - neither takes the a8xx_gen1 erratum (doubled per-wave private memory) or THREAD128;
//   - cache keys are per chip.
// Function constants are all given the value 1. A function that needs linked functions this tool does not have fails
// alike on every chip and is only counted. usage: test_air_a8xx_gen2 <library.metallib>...
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/air_to_nir_cabi.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const uint32_t chips[3] = {NM_AIR_CHIP_ADRENO_829, NM_AIR_CHIP_ADRENO_840, NM_AIR_CHIP_ADRENO_830_KGSL};
    NmAirCompiler *comp[3] = {};
    for (int i = 0; i < 3; ++i) {
        if (nm_air_compiler_create(chips[i], &comp[i]) != NM_AIR_OK || !nm_air_compiler_has_mesa_backend(comp[i])) {
            std::fprintf(stderr, "FAIL: no compiler for 0x%08x\n", chips[i]);
            return 1;
        }
    }
    NmAirCompiler *other = nullptr;
    for (const uint32_t bad : {0x44030a00u, 0x44030a10u, 0x44030a30u}) {
        if (nm_air_compiler_create(bad, &other) != NM_AIR_ERR_UNSUPPORTED_CHIP) {
            std::fprintf(stderr, "FAIL: 0x%08x accepted\n", bad);
            return 1;
        }
    }
    unsigned failures = 0, total = 0, total_ok = 0, total_bad = 0, total_gen1_diff = 0;
    for (int ai = 1; ai < argc; ++ai) {
        std::ifstream f(argv[ai], std::ios::binary);
        const std::vector<uint8_t> lib((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        NmAirFunctionDesc *fns = nullptr;
        uint32_t count = 0;
        const NmAirStatus ls = nm_air_metallib_list_functions(lib.data(), lib.size(), 0, &fns, &count);
        if (ls != NM_AIR_OK) {
            std::printf("skip %s: list rc=%d\n", argv[ai], ls);
            continue;
        }
        unsigned ok = 0, bad = 0, gen1_diff = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto &d = fns[i];
            if (d.stage != NM_AIR_STAGE_VERTEX && d.stage != NM_AIR_STAGE_FRAGMENT && d.stage != NM_AIR_STAGE_COMPUTE) continue;
            ++total;
            NmAirCompileRequest req{};
            req.metallib_bytes = lib.data();
            req.metallib_size = lib.size();
            req.function_name = d.name;
            req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
            if (d.stage == NM_AIR_STAGE_FRAGMENT) req.flags |= NM_AIR_FLAG_FS_DESC_SET_1;
            // Function constants, when the function has any: every one of them 1 (true).
            std::vector<NmAirFuncConstValue> fcs;
            NmAirFuncConstInfo *info = nullptr;
            uint32_t info_count = 0;
            if (nm_air_metallib_list_function_constants(lib.data(), lib.size(), d.name, &info, &info_count) == NM_AIR_OK) {
                for (uint32_t j = 0; j < info_count; ++j) {
                    NmAirFuncConstValue v{};
                    v.index = info[j].index;
                    v.type = info[j].type;
                    v.data[0] = 1;
                    fcs.push_back(v);
                }
                nm_air_metallib_free_function_constants(info);
            }
            req.func_constants = fcs.empty() ? nullptr : fcs.data();
            req.func_constant_count = static_cast<uint32_t>(fcs.size());
            NmAirCompiledShader s[3]{};
            NmAirStatus st[3];
            for (int c = 0; c < 3; ++c) st[c] = nm_air_compile(comp[c], &req, &s[c]);
            auto fail = [&](const char *why) {
                if (++failures <= 20) std::fprintf(stderr, "FAIL %s %s: %s (rc %d / %d / %d)\n", argv[ai], d.name, why, st[0], st[1], st[2]);
            };
            if (st[0] != st[1]) fail("A829 and A840 disagree");
            if (st[0] == NM_AIR_OK && st[1] == NM_AIR_OK) {
                ++ok;
                const auto &a = s[0], &b = s[1];
                if (a.ir3_byte_count != b.ir3_byte_count || std::memcmp(a.ir3_bytes, b.ir3_bytes, a.ir3_byte_count) != 0)
                    fail("machine code differs from the A840's");
                if (a.reflection.chip_id != chips[0]) fail("reflection chip");
                if (a.reflection.flags & (NM_AIR_REFL_QCTDD10982019_PVTMEM2X | NM_AIR_REFL_DOUBLE_THREADSIZE))
                    fail("a8xx_gen1 erratum or THREAD128 on the A829");
                if (a.reflection.max_waves > 32u) fail("max_waves");
                if (st[2] == NM_AIR_OK && (s[2].ir3_byte_count != a.ir3_byte_count ||
                                           std::memcmp(s[2].ir3_bytes, a.ir3_bytes, a.ir3_byte_count) != 0))
                    ++gen1_diff;
                NmAirCacheKey k[2]{};
                if (nm_air_cache_compute_key(chips[0], &req, &k[0]) != NM_AIR_OK ||
                    nm_air_cache_compute_key(chips[1], &req, &k[1]) != NM_AIR_OK || !std::memcmp(&k[0], &k[1], sizeof(k[0])))
                    fail("cache keys");
            } else {
                ++bad;
            }
            for (auto &x : s) nm_air_shader_free(&x);
        }
        nm_air_metallib_free_functions(fns);
        const char *base = std::strrchr(argv[ai], '/');
        std::printf("%5u compiled, %4u refused alike, %5u differ on the A830  %s\n", ok, bad, gen1_diff, base ? base + 1 : argv[ai]);
        std::fflush(stdout);
        total_ok += ok; total_bad += bad; total_gen1_diff += gen1_diff;
    }
    for (auto *c : comp) nm_air_compiler_destroy(c);
    std::printf("%s: %u functions: %u compile for the A829 to the A840's exact machine code, %u refused alike, %u differ on the A830\n",
                failures ? "FAIL" : "PASS", total, total_ok, total_bad, total_gen1_diff);
    return failures ? 1 : 0;
}
