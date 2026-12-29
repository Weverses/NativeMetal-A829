// SPDX-License-Identifier: BSD-2-Clause-Patent
// Export the MSL from tools/nm-gpubench/tests/half_select.mm with
// -DNM_FETCH_SAVE_LIBRARY. Run twice, NM_AIR_HALF_SELECT=0 then 1,
// with the same metallib and initially empty cache directory.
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
    const char *mode = std::getenv("NM_AIR_HALF_SELECT");
    CHECK(mode && (!std::strcmp(mode, "0") || !std::strcmp(mode, "1")));
    const bool enabled = mode[0] == '1';
    CHECK((std::strstr(nm_air_compiler_revision(), "-halfsel") != nullptr) == enabled);
    std::ifstream input(argv[1], std::ios::binary);
    std::vector<uint8_t> lib(std::istreambuf_iterator<char>(input), {});
    CHECK(!lib.empty());
    NmAirCompiler *compiler = nullptr;
    CHECK(nm_air_compiler_create(NM_AIR_CHIP_ADRENO_829, &compiler) == NM_AIR_OK);
    for (auto name : {"half_lanes", "half_branch", "half_shared"}) {
        NmAirCompileRequest req{};
        req.metallib_bytes = lib.data();
        req.metallib_size = lib.size();
        req.function_name = name;
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_TIER2_ARGBUF;
        NmAirCompiledShader shader{};
        NmAirProfile profile{};
        auto inspect = req;
        inspect.flags |= NM_AIR_FLAG_CAPTURE_NIR | NM_AIR_FLAG_CAPTURE_DISASM;
        CHECK(nm_air_compile_profiled(compiler, &inspect, &shader, &profile) == NM_AIR_OK);
        CHECK(shader.nir_utf8 && shader.disasm_utf8 && !profile.spill_bytes);
        // Two loop iterations per bulk body and one in the tail, four
        // scalar results each. The shared widening must stay live.
        const bool folded = enabled && std::strcmp(name, "half_shared");
        unsigned conversions = 0;
        for (auto *p = shader.nir_utf8; (p = std::strstr(p, " = f2f32 ")); ++p) ++conversions;
        CHECK(conversions == (folded ? 12u : 24u));
        CHECK((std::strstr(shader.disasm_utf8, "sel.b16 ") != nullptr) == folded);
        CHECK(shader.reflection.subgroup_size == 64 && !shader.reflection.pvtmem_size_bytes);
        // The first request of each policy must miss, even on identical
        // machine code, and the second must recover the selected code.
        for (int warm = 0; warm < 2; ++warm) {
            NmAirCompiledShader cached{};
            int hit = -1;
            CHECK(nm_air_compile_cached(compiler, argv[2], &req, &cached, &hit) == NM_AIR_OK);
            CHECK(hit == warm && cached.ir3_byte_count == shader.ir3_byte_count);
            CHECK(!std::memcmp(cached.ir3_bytes, shader.ir3_bytes, shader.ir3_byte_count));
            CHECK(cached.reflection.max_waves == profile.max_waves);
            nm_air_shader_free(&cached);
        }
        std::printf("PASS %s widen=%u instr=%u regs=%u waves=%u sy=%u ss=%u\n", name,
                    conversions, profile.instructions, profile.full_regs, profile.max_waves, profile.sy, profile.ss);
        nm_air_shader_free(&shader);
    }
    nm_air_compiler_destroy(compiler);
}
