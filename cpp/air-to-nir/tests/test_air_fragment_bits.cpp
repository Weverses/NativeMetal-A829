// SPDX-License-Identifier: BSD-2-Clause-Patent
// Export tools/nm-gpubench/tests/fragment_bits.mm with -DNM_FETCH_SAVE_LIBRARY.
// Run this check with that metallib and an initially empty shared cache, once
// per combination of NM_AIR_FS_GLOBAL_ADDR, NM_AIR_NO_BITREV_FOLD,
// NM_AIR_FS_LOOP_PRESSURE and NM_AIR_FS_SELECT_FOLD (0/1).
#include "air_to_nir/air_cache_cabi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char **argv) {
    CHECK(argc == 3);
    const char *pressure = std::getenv("NM_AIR_FS_LOOP_PRESSURE");
    CHECK(!pressure || !std::strcmp(pressure, "0") || !std::strcmp(pressure, "1"));
    const bool all_loops = pressure && pressure[0] == '1';
    const char *mode = std::getenv("NM_AIR_FS_GLOBAL_ADDR");
    const char *no_fold = std::getenv("NM_AIR_NO_BITREV_FOLD");
    CHECK(mode && (!std::strcmp(mode, "0") || !std::strcmp(mode, "1")));
    CHECK(no_fold && (!std::strcmp(no_fold, "0") || !std::strcmp(no_fold, "1")));
    CHECK((std::strstr(nm_air_compiler_revision(), "-fsaddr") != nullptr) == (mode[0] == '1'));
    CHECK((std::strstr(nm_air_compiler_revision(), "-nobitrev") != nullptr) == (no_fold[0] == '1'));
    CHECK((std::strstr(nm_air_compiler_revision(), "-fsloop") != nullptr) == all_loops);
    const char *fold = std::getenv("NM_AIR_FS_SELECT_FOLD");
    const bool fold_cases = !fold || std::strcmp(fold, "0");
    CHECK((std::strstr(nm_air_compiler_revision(), "-fscase") != nullptr) == fold_cases);
    CHECK((std::strstr(nm_air_compiler_revision(), "-casepressure") != nullptr) == (fold_cases && !pressure));
    std::ifstream input(argv[1], std::ios::binary);
    std::vector<uint8_t> lib(std::istreambuf_iterator<char>(input), {});
    CHECK(!lib.empty());
    NmAirCompiler *compiler = nullptr;
    CHECK(nm_air_compiler_create(NM_AIR_CHIP_ADRENO_829, &compiler) == NM_AIR_OK);
    for (auto name : {"scrambled", "gather_fields", "branch_taps", "case_map"}) {
        NmAirCompileRequest req{};
        req.metallib_bytes = lib.data();
        req.metallib_size = lib.size();
        req.function_name = name;
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS |
                    NM_AIR_FLAG_TIER2_ARGBUF | NM_AIR_FLAG_FS_DESC_SET_1;
        if (!std::strcmp(name, "branch_taps") || !std::strcmp(name, "case_map")) req.flags &= ~NM_AIR_FLAG_TIER2_ARGBUF;
        NmAirCompiledShader shader{};
        NmAirProfile profile{};
        auto inspect = req;
        inspect.flags |= NM_AIR_FLAG_CAPTURE_NIR | NM_AIR_FLAG_CAPTURE_DISASM;
        CHECK(nm_air_compile_profiled(compiler, &inspect, &shader, &profile) == NM_AIR_OK);
        CHECK(shader.nir_utf8 && shader.disasm_utf8 && !profile.spill_bytes);
        if (!std::strcmp(name, "scrambled"))
            CHECK((std::strstr(shader.disasm_utf8, "bfrev.b") != nullptr) == (no_fold[0] == '0'));
        else if (!std::strcmp(name, "branch_taps")) {
            CHECK(profile.max_waves == (all_loops ? 32u : 16u));
        } else if (!std::strcmp(name, "case_map")) {
            // The folded program consumes original predicates rather than
            // rebuilding integer tags and comparing them in the loop.
            CHECK(profile.instructions == (fold_cases ? 98u : 106u));
        } else {
            CHECK((std::strstr(shader.disasm_utf8, "ldg.a.") != nullptr) == (mode[0] == '1'));
            CHECK(profile.ldg == 9);
        }
        CHECK(shader.reflection.subgroup_size == 64 && !shader.reflection.pvtmem_size_bytes);
        for (int warm = 0; warm < 2; ++warm) {
            NmAirCompiledShader cached{};
            int hit = -1;
            CHECK(nm_air_compile_cached(compiler, argv[2], &req, &cached, &hit) == NM_AIR_OK);
            CHECK(hit == warm && cached.ir3_byte_count == shader.ir3_byte_count);
            CHECK(!std::memcmp(cached.ir3_bytes, shader.ir3_bytes, shader.ir3_byte_count));
            CHECK(cached.reflection.max_waves == profile.max_waves);
            nm_air_shader_free(&cached);
        }
        std::printf("PASS %s addr=%s nobitrev=%s loop=%s cases=%u instr=%u regs=%u waves=%u sy=%u ss=%u\n", name,
                    mode, no_fold, pressure ? pressure : "auto", unsigned(fold_cases), profile.instructions,
                    profile.full_regs, profile.max_waves, profile.sy, profile.ss);
        nm_air_shader_free(&shader);
    }
    nm_air_compiler_destroy(compiler);
}
