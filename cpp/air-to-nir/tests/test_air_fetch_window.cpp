// SPDX-License-Identifier: BSD-2-Clause-Patent
// test_air_fetch_window fetch.metallib EMPTY_CACHE_DIR
// Use the Metal source in tools/nm-gpubench/tests/fetch_window.mm, compiled
// on macOS 26C5035r. See tools/nm-gpubench/tests/fetch_window.md.
#include "air_to_nir/air_cache_cabi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct Sample {
    NmAirProfile p;
    size_t size;
    uint8_t bytes[16384];
    bool same(const Sample &other) const {
        return size == other.size && !std::memcmp(bytes, other.bytes, size);
    }
};
constexpr const char *names[] = {"tex_lags", "buf_lags", "buf_control"};
enum Mode { Base, Auto, Forced, Modes };
struct Results { Sample samples[Modes][3]; };

int main(int argc, char **argv) {
    CHECK(argc == 3);
    std::ifstream input(argv[1], std::ios::binary);
    std::vector<uint8_t> lib(std::istreambuf_iterator<char>(input), {});
    CHECK(!lib.empty());
    auto *results = static_cast<Results *>(mmap(nullptr, sizeof(Results), PROT_READ | PROT_WRITE,
                                               MAP_ANON | MAP_SHARED, -1, 0));
    CHECK(results != MAP_FAILED);
    // Revision and scheduler controls are read once per process. Share a
    // single cache directory: a missing key discriminator makes a cold hit.
    for (int mode = Base; mode < Modes; ++mode) {
        auto pid = fork();
        CHECK(pid >= 0);
        if (pid) {
            int status;
            CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
            continue;
        }
        setenv("NM_AIR_FETCH_WINDOW", mode == Base ? "0" : "1", 1);
        if (mode == Forced) setenv("NM_IR3_TUNE", "max=10", 1);
        else unsetenv("NM_IR3_TUNE");
        NmAirCompiler *compiler = nullptr;
        CHECK(nm_air_compiler_create(NM_AIR_CHIP_ADRENO_829, &compiler) == NM_AIR_OK);
        CHECK((std::strstr(nm_air_compiler_revision(), "-fetch-window10") != nullptr) == (mode == Auto));
        for (unsigned i = 0; i < 3; ++i) {
            NmAirCompileRequest req{};
            req.metallib_bytes = lib.data();
            req.metallib_size = lib.size();
            req.function_name = names[i];
            req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_TIER2_ARGBUF;
            auto &row = results->samples[mode][i];
            NmAirCompiledShader shader{};
            CHECK(nm_air_compile_profiled(compiler, &req, &shader, &row.p) == NM_AIR_OK);
            CHECK(!row.p.spill_bytes && row.p.instructions && shader.reflection.subgroup_size == 64);
            row.size = shader.ir3_byte_count;
            CHECK(row.size && row.size <= sizeof(row.bytes));
            std::memcpy(row.bytes, shader.ir3_bytes, row.size);
            nm_air_shader_free(&shader);
            for (int warm = 0; warm < 2; ++warm) {
                int hit = -1;
                CHECK(nm_air_compile_cached(compiler, argv[2], &req, &shader, &hit) == NM_AIR_OK);
                CHECK(hit == warm && row.size == shader.ir3_byte_count);
                CHECK(!std::memcmp(row.bytes, shader.ir3_bytes, row.size));
                CHECK(shader.reflection.full_reg_footprint == row.p.full_regs);
                CHECK(shader.reflection.max_waves == row.p.max_waves && !shader.reflection.pvtmem_size_bytes);
                nm_air_shader_free(&shader);
            }
        }
        nm_air_compiler_destroy(compiler);
        _exit(0);
    }
    for (unsigned i = 0; i < 3; ++i) {
        const auto &base = results->samples[Base][i], &chosen = results->samples[Auto][i];
        const auto &forced = results->samples[Forced][i];
        CHECK(!forced.same(base));
        if (i == 1) {
            CHECK(chosen.same(forced) && chosen.p.instructions < base.p.instructions);
            CHECK(chosen.p.max_waves >= base.p.max_waves);
            CHECK(chosen.p.sy <= base.p.sy && chosen.p.ss < base.p.ss);
        } else {
            // The texture candidate needs more (ss). The short buffer
            // candidate cuts instructions but doesn't save a sync.
            CHECK(chosen.same(base));
            CHECK(i == 0 ? forced.p.ss > base.p.ss :
                           forced.p.instructions < base.p.instructions &&
                           forced.p.sy == base.p.sy && forced.p.ss == base.p.ss);
        }
        std::printf("PASS %s registers=%u->%u waves=%u->%u instructions=%u->%u sy=%u->%u ss=%u->%u\n", names[i],
                    base.p.full_regs, chosen.p.full_regs, base.p.max_waves, chosen.p.max_waves,
                    base.p.instructions, chosen.p.instructions, base.p.sy, chosen.p.sy, base.p.ss, chosen.p.ss);
    }
    munmap(results, sizeof(Results));
}
