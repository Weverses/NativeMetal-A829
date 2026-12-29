// SPDX-License-Identifier: BSD-2-Clause-Patent
// The runner supplies the same exported Metal library and cache to both
// processes. The automatic setting of the bundle is intentionally irrelevant.
#include "air_to_nir/air_cache_cabi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char **argv) {
    CHECK(argc == 4);
    const char *mode = std::getenv("NM_AIR_CONST_WINDOWS");
    CHECK(mode && (!std::strcmp(mode, "0") || !std::strcmp(mode, "1")));
    bool enabled = mode[0] == '1';
    CHECK((std::strstr(nm_air_compiler_revision(), "-constwin") != nullptr) == enabled);
    const char *guard_mode = std::getenv("NM_AIR_GUARDED_WINDOWS");
    bool guarded = enabled && (!guard_mode || std::strcmp(guard_mode, "0") != 0);
    CHECK((std::strstr(nm_air_compiler_revision(), "-guardwin") != nullptr) == guarded);
    std::ifstream file(argv[1], std::ios::binary);
    std::vector<uint8_t> lib(std::istreambuf_iterator<char>(file), {});
    CHECK(!lib.empty());
    NmAirCompiler *compiler = nullptr;
    CHECK(nm_air_compiler_create(NM_AIR_CHIP_ADRENO_829, &compiler) == NM_AIR_OK);
    for (const auto *name : {"window", "outside", "prior_store", "shifted", "as1", "writable", "barrier",
                            "guarded_window", "sibling", "guarded_store", "guarded_offset", "guarded_device"}) {
        NmAirCompileRequest req{};
        req.metallib_bytes = lib.data();
        req.metallib_size = lib.size();
        req.function_name = name;
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_TIER2_ARGBUF |
                    NM_AIR_FLAG_ALIAS_VARIANT;
        auto debug = req;
        debug.flags |= NM_AIR_FLAG_CAPTURE_NIR;
        NmAirProfile p{};
        NmAirCompiledShader shader{};
        CHECK(nm_air_compile_profiled(compiler, &debug, &shader, &p) == NM_AIR_OK);
        CHECK(shader.nir_utf8 && p.instructions && !shader.reflection.pvtmem_size_bytes);

        // Four fields are conditional. The entry witnesses may have been
        // vectorized; inspect the actual loop loads, not the anchor count.
        unsigned conditional = 0, speculated = 0;
        const char *loop = std::strstr(shader.nir_utf8, "loop {");
        CHECK(loop);
        // An upper witness in a sibling branch can follow this loop in
        // textual order. Count only accesses in the loop's own braces.
        const char *limit = loop + std::strlen("loop {");
        int depth = 1;
        for (; *limit && depth; ++limit) depth += (*limit == '{') - (*limit == '}');
        CHECK(!depth);
        for (auto *at = loop; (at = std::strstr(at, "@load_global_offset ")) && at < limit; ++at) {
            const char *end = std::strchr(at, '\n');
            CHECK(end);
            ++conditional;
            if (std::string(at, end).find("speculatable") != std::string::npos) ++speculated;
        }
        const bool moved = enabled && !std::strcmp(name, "window");
        const bool hoisted = guarded && !std::strcmp(name, "guarded_window");
        CHECK(conditional == (hoisted ? 0 : 4) && speculated == (moved ? 4 : 0));
        if (hoisted) {
            // Move only after the conditional upper witness, never into the
            // unconditional preamble, even if no thread takes the branch.
            const char *upper = std::strstr(shader.nir_utf8, "(base=92,");
            CHECK(upper && upper < loop);
            const std::string region(upper, loop);
            CHECK(region.find("speculatable") == std::string::npos);
            for (auto offset : {20, 32, 56, 76})
                CHECK(region.find("(base=" + std::to_string(offset) + ",") != std::string::npos);
        }
        if (!std::strcmp(name, "window")) CHECK(moved ? p.ldg == 0 : p.ldg > 0);
        // Every policy needs its own cold miss and then an identical warm hit.
        for (int warm = 0; warm <= 1; ++warm) {
            NmAirCompiledShader cached{};
            int hit = -1;
            CHECK(nm_air_compile_cached(compiler, argv[2], &req, &cached, &hit) == NM_AIR_OK);
            CHECK(hit == warm && cached.ir3_byte_count == shader.ir3_byte_count);
            CHECK(!std::memcmp(shader.ir3_bytes, cached.ir3_bytes, shader.ir3_byte_count));
            CHECK(cached.reflection.max_waves == p.max_waves);
            nm_air_shader_free(&cached);
        }
        std::ofstream code(std::string(argv[3]) + "/" + name, std::ios::binary);
        code.write(reinterpret_cast<const char *>(shader.ir3_bytes), shader.ir3_byte_count);
        code.close();
        CHECK(code.good());
        std::printf("PASS policy=%s %s in_loop=%u spec=%u ldg=%u instr=%u regs=%u waves=%u sy=%u ss=%u\n",
                    guarded ? "guarded" : mode, name, conditional, speculated, p.ldg, p.instructions, p.full_regs, p.max_waves, p.sy, p.ss);
        nm_air_shader_free(&shader);
    }
    nm_air_compiler_destroy(compiler);
}
