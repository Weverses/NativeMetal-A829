// SPDX-License-Identifier: MIT
// Compile every function of the given Metal libraries for the A829, the A840 and the A830 and compare.
//   - the A829 compiles exactly what the A840 compiles (one generation, a8xx_gen2: same register file, same options),
//     to the same machine code;
//   - neither takes the a8xx_gen1 erratum (doubled per-wave private memory) or THREAD128;
//   - cache keys are per chip;
//   - every resource is where the Metal front end writes its descriptor (NM_AIR_FRONT_FIXED_SLOTS in air_to_nir.cpp).
// Function constants are all given the value 1. A function that needs linked functions this tool does not have fails
// alike on every chip and is only counted. In the library after --own (a8xx_gen2_cases.metal) every function has to
// compile, and x_same to the machine code of x.
// usage: test_air_a8xx_gen2 [--own <library.metallib>] <library.metallib>...
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/air_to_nir_cabi.h"

#include "air_to_nir/mip_write.hpp"

#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <vector>

// objc/NativeAdrenoMetalV2 fills these slots (pm4_a740/descriptors_a740.h, NM_A740_SLOT_*). A shader that reads any other one
// gets whatever is there. Returns what is wrong with a binding, or null.
static const char *not_filled_in(const NmAirBinding &b) {
    if (b.desc_set > 1u) return "descriptor set";
    if (b.kind == NM_AIR_BIND_BUFFER_THREADGROUP) return nullptr;   // no descriptor
    if (b.desc_slot >= 256u) return "slot of an argument buffer's member";   // 256 + B * 32 + id
    switch (b.kind) {
        case NM_AIR_BIND_BUFFER_DEVICE:
        case NM_AIR_BIND_BUFFER_CONSTANT:
        case NM_AIR_BIND_ARGUMENT_BUFFER:
        case NM_AIR_BIND_VISIBLE_FN_TABLE:
            return b.desc_slot == b.metal_index && b.desc_slot < 32u ? nullptr : "buffer slot";
        case NM_AIR_BIND_TEXTURE: return b.desc_slot == 32u + b.metal_index && b.metal_index < 128u ? nullptr : "texture slot";
        case NM_AIR_BIND_SAMPLER: return b.desc_slot == 160u + b.metal_index && b.metal_index < 16u ? nullptr : "sampler slot";
        case NM_AIR_BIND_INLINE_SAMPLER: return b.desc_slot >= 176u && b.desc_slot < 192u ? nullptr : "inline sampler slot";
        case NM_AIR_BIND_FRAMEBUFFER_FETCH: return b.desc_slot >= 192u && b.desc_slot < 200u ? nullptr : "framebuffer fetch slot";
        default: return "kind of binding";
    }
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    // A stale or malformed cache record must not address someone else's slots.
    nm::mip::Layout layout{};
    if (layout.append(128, 232, 16) || layout.append(0, 256, 16) || layout.append(0, 232, 15) ||
        !layout.append(0, 232, 16) || layout.append(0, 216, 16) || layout.end() != 248) {
        std::fprintf(stderr, "FAIL: mip table validation\n");
        return 1;
    }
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
    const bool has_own = argc > 2 && !std::strcmp(argv[1], "--own");
    for (int ai = has_own ? 2 : 1; ai < argc; ++ai) {
        const bool own = has_own && ai == 2;
        std::map<std::string, std::string> code;
        std::ifstream f(argv[ai], std::ios::binary);
        const std::vector<uint8_t> lib((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        NmAirFunctionDesc *fns = nullptr;
        uint32_t count = 0;
        const NmAirStatus ls = nm_air_metallib_list_functions(lib.data(), lib.size(), 0, &fns, &count);
        if (ls != NM_AIR_OK) {
            std::printf("%s %s: list rc=%d\n", own ? "FAIL" : "skip", argv[ai], ls);
            failures += own;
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
            req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_TIER2_ARGBUF;   // as the front end on the A829
            if (d.stage == NM_AIR_STAGE_COMPUTE) req.flags |= NM_AIR_FLAG_ALIAS_VARIANT;
            if (own) req.flags |= NM_AIR_FLAG_CAPTURE_DISASM;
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
            auto compile = [&](int c) { st[c] = nm_air_compile(comp[c], &req, &s[c]); };
            if (own && total == 1) {
                // Race first-use scheduler initialization on independent compiler
                // instances. Run with ThreadSanitizer to catch unsynchronized writes.
                std::barrier start(3);
                auto concurrent = [&](int c) { start.arrive_and_wait(); compile(c); };
                std::thread a(concurrent, 0), b(concurrent, 1);
                concurrent(2);
                a.join();
                b.join();
            } else {
                for (int c = 0; c < 3; ++c) compile(c);
            }
            auto fail = [&](const char *why) {
                if (++failures <= 20) std::fprintf(stderr, "FAIL %s %s: %s (rc %d / %d / %d)\n", argv[ai], d.name, why, st[0], st[1], st[2]);
            };
            if (st[0] != st[1]) fail("A829 and A840 disagree");
            if (own && st[0] != NM_AIR_OK) fail(s[0].error_detail_utf8 ? s[0].error_detail_utf8 : "has to compile");
            if (own && st[0] == NM_AIR_OK) code[d.name].assign(reinterpret_cast<const char *>(s[0].ir3_bytes), s[0].ir3_byte_count);
            if (st[0] == NM_AIR_OK && st[1] == NM_AIR_OK) {
                ++ok;
                const auto &a = s[0], &b = s[1];
                if (a.ir3_byte_count != b.ir3_byte_count || std::memcmp(a.ir3_bytes, b.ir3_bytes, a.ir3_byte_count) != 0)
                    fail("machine code differs from the A840's");
                if (a.reflection.chip_id != chips[0]) fail("reflection chip");
                if (a.reflection.flags & (NM_AIR_REFL_QCTDD10982019_PVTMEM2X | NM_AIR_REFL_DOUBLE_THREADSIZE))
                    fail("a8xx_gen1 erratum or THREAD128 on the A829");
                if (a.reflection.max_waves > 32u) fail("max_waves");
                if (own && !std::strncmp(d.name, "guarded_", 8)) {
                    // A uniform pointer behind a divergent test cannot be
                    // dereferenced in the once-per-wave preamble or before
                    // the branch. A uniform descriptor load is still fine.
                    const std::string isa = a.disasm_utf8 ? a.disasm_utf8 : "";
                    const auto end = isa.find("shpe");
                    const auto branch = isa.find("br", end == std::string::npos ? 0 : end);
                    const auto load = isa.find("ldg.");
                    if (load == std::string::npos || branch >= load)
                        fail("raw pointer dereference before its guard");
                }
                if (own && d.stage == NM_AIR_STAGE_COMPUTE) {
                    NmAirCompileRequest profiled = req;
                    profiled.flags |= NM_AIR_FLAG_CAPTURE_DISASM;
                    NmAirCompiledShader exact{};
                    NmAirProfile facts{};
                    const auto rc = nm_air_compile_profiled(comp[0], &profiled, &exact, &facts);
                    if (rc != NM_AIR_OK || exact.ir3_byte_count != a.ir3_byte_count ||
                        std::memcmp(exact.ir3_bytes, a.ir3_bytes, a.ir3_byte_count))
                        fail("profiling changed the machine code");
                    if (!facts.instructions || facts.max_waves != a.reflection.max_waves ||
                        facts.full_regs != a.reflection.full_reg_footprint || facts.half_regs != a.reflection.half_reg_footprint ||
                        facts.spill_bytes > a.reflection.pvtmem_size_bytes || facts.constlen != a.reflection.constlen_vec4s ||
                        !exact.disasm_bytes || !exact.disasm_utf8) fail("profile facts or disassembly");
                    if (!std::strcmp(d.name, "filter36") || !std::strcmp(d.name, "nested36")) {
                        const char *mode = std::getenv("NM_AIR_SAMPLES");
                        const bool batched = !mode || mode[0] != '0';
                        if (facts.spill_bytes || facts.isam_v < 36 || (facts.sy < 24) != batched)
                            fail("bounded filter fetch batch");
                    }
                    if (!std::strcmp(d.name, "shuffle4") || !std::strcmp(d.name, "quad_lanes") ||
                        !std::strcmp(d.name, "active4") || !std::strcmp(d.name, "dependent")) {
                        const char *mode = std::getenv("NM_AIR_SHUFFLE_GROUP");
                        const bool grouped = !mode || mode[0] != '0';
                        const char *loops = !std::strcmp(d.name, "dependent") ? ", 3 loops" :
                                             grouped ? ", 1 loops" : ", 4 loops";
                        if (!std::strstr(exact.disasm_utf8, loops)) fail("shared shuffle loop or input dependency");
                    }
                    if (!std::strcmp(d.name, "walk") &&
                        (!(facts.isam_v + facts.ldib + facts.ldg) || !(facts.stib + facts.stg) || !facts.sy))
                        fail("profile did not count memory instructions");
                    if (!std::strncmp(d.name, "counted_", 8)) {
                        const char *off = std::getenv("NM_AIR_LOOPS");
                        const bool enabled = !off || *off != '0';
                        const bool strided = !std::strcmp(d.name, "counted_stride");
                        const bool packed = std::strstr(exact.disasm_utf8, "(u32)(xyzw)") != nullptr;
                        if (!strided && packed != enabled) fail("unexpected scalar/vec4 load for counted loop");
                        if (strided && facts.isam_v != (enabled ? 5u : 1u)) fail("strided bulk and tail loads");
                        if (facts.spill_bytes || facts.max_waves != 32u) fail("counted loop lost occupancy");
                    }
                    if (!std::strncmp(d.name, "grouped_", 8)) {
                        auto enabled = [](const char *key) {
                            const char *v = std::getenv(key);
                            return !v || v[0] != '0';
                        };
                        const bool extended = enabled("NM_AIR_LOOPS") && enabled("NM_AIR_LOOPS3");
                        const bool packed = std::strstr(exact.disasm_utf8, "(u32)(xyzw)") != nullptr;
                        unsigned adds = 0;
                        for (const char *p = exact.disasm_utf8; (p = std::strstr(p, "atomic.b.add.")); ++p)
                            ++adds;
                        if (!std::strcmp(d.name, "grouped_row") && packed != extended)
                            fail("clamp interior vectorization");
                        if (!std::strcmp(d.name, "grouped_fixed") && extended && facts.isam_v != 5)
                            fail("non-unit fixed trip count did not keep four copies and a scalar tail");
                        if (!std::strcmp(d.name, "grouped_votes") && adds != (extended ? 5u : 1u))
                            fail("unexpected number of ordered atomic additions");
                        if (!std::strcmp(d.name, "grouped_used") && adds != 1)
                            fail("unrolled a consumed atomic result");
                    }
                    nm_air_shader_free(&exact);
                }
                if (own && (!std::strncmp(d.name, "regroup_", 8) || !std::strcmp(d.name, "grid_high_bit") ||
                            !std::strcmp(d.name, "deep_barrier") || !std::strcmp(d.name, "walk"))) {
                    const bool independent = !std::strcmp(d.name, "regroup_grid") || !std::strcmp(d.name, "walk");
                    if (bool(a.reflection.flags & NM_AIR_REFL_CS_GROUP_INDEPENDENT) != independent)
                        fail("group independence");
                    const bool quads = !std::strcmp(d.name, "regroup_quad_op") ||
                                       !std::strcmp(d.name, "regroup_quad_vec");
                    const bool ids = !independent && std::strcmp(d.name, "deep_barrier") &&
                        std::strcmp(d.name, "regroup_simd") && std::strcmp(d.name, "regroup_lane") &&
                        std::strcmp(d.name, "regroup_vote") &&
                        std::strncmp(d.name, "regroup_quad", 12) && std::strcmp(d.name, "regroup_shared");
                    if (a.reflection.cs_pairing != (quads ? NM_AIR_PAIR_QUADS :
                                                    ids ? NM_AIR_PAIR_ELIGIBLE : NM_AIR_PAIR_NONE))
                        fail("logical group eligibility");
                    NmAirCacheKey previous{};
                    for (unsigned axis = 1; axis <= 3; ++axis) {
                        auto pair = req;
                        pair.flags |= axis * NM_AIR_FLAG_PAIR_X;
                        pair.local_size_override[0] = 4;
                        // Vector quad: 4x8x1 -> 4x16x1 is safe; doubling X isn't.
                        // Scalar quad: only Z keeps the 4x8x2 halves contiguous.
                        const bool flat = !std::strcmp(d.name, "regroup_quad_vec");
                        pair.local_size_override[1] = flat ? 16 : 8;
                        pair.local_size_override[2] = flat ? 1 : 2;
                        NmAirCompiledShader spec{};
                        const auto status = nm_air_compile(comp[0], &pair, &spec);
                        const bool allowed = ids || (quads && axis == (flat ? 2 : 3));
                        if (quads && allowed && (!(spec.reflection.flags & NM_AIR_REFL_CS_FORCE_LINEAR) ||
                                                 !(spec.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS)))
                            fail("quad pairing lost subgroup reflection");
                        if ((status == NM_AIR_OK) != allowed ||
                            (allowed && (spec.reflection.cs_pairing != axis ||
                                     std::memcmp(spec.reflection.local_size, pair.local_size_override, 12))))
                            fail("pair axis or rejection");
                        if ((quads || !std::strcmp(d.name, "regroup_ids")) && status == NM_AIR_OK) {
                            NmAirCacheKey key{};
                            NmAirCompiledShader warm{};
                            const std::string dir = std::string(argv[ai]) + ".cache";
                            if (nm_air_cache_compute_key(chips[0], &pair, &key) != NM_AIR_OK ||
                                !std::memcmp(&key, &previous, sizeof(key)) ||
                                nm_air_cache_store(dir.c_str(), &key, &spec) < 0 ||
                                nm_air_cache_load(dir.c_str(), chips[0], &key, &warm) != NM_AIR_CACHE_HIT ||
                                warm.reflection.cs_pairing != axis)
                                fail("paired cache identity and disk round trip");
                            previous = key;
                            nm_air_shader_free(&warm);
                            pair.flags = (pair.flags & ~NM_AIR_FLAG_ALIAS_VARIANT) | NM_AIR_FLAG_ALIAS_SAFE;
                            NmAirCompiledShader safe{};
                            if (nm_air_compile(comp[0], &pair, &safe) != NM_AIR_OK ||
                                safe.reflection.cs_pairing != axis || safe.reflection.cs_alias.reads)
                                fail("paired conservative alias fallback");
                            nm_air_shader_free(&safe);
                        }
                        nm_air_shader_free(&spec);
                    }
                    if (!std::strcmp(d.name, "regroup_ids") || quads || !std::strcmp(d.name, "regroup_vote")) {
                        // Identical physical shape, different logical size. Flat
                        // variants instead use the requested logical size as key.
                        NmAirCacheKey last{};
                        for (unsigned mode : {3u, 11u, 6u}) {
                            auto trial = req;
                            trial.flags |= mode * NM_AIR_FLAG_PAIR_X;
                            trial.local_size_override[0] = 1;
                            trial.local_size_override[1] = 8;
                            trial.local_size_override[2] = mode == NM_AIR_PAIR_UNIFORM_Z ? 4 : 16;
                            NmAirCompiledShader spec{};
                            auto status = nm_air_compile(comp[0], &trial, &spec);
                            if ((status == NM_AIR_OK) != ids) fail("wide or uniform-Z eligibility");
                            if (status == NM_AIR_OK) {
                                const auto &r = spec.reflection;
                                const bool flat = mode == NM_AIR_PAIR_UNIFORM_Z;
                                if (r.cs_pairing != mode || r.local_size[0] != 1 ||
                                    r.local_size[1] != (flat ? 64 : 8) || r.local_size[2] != (flat ? 1 : 16))
                                    fail("wide or uniform-Z geometry");
                                const std::string dir = std::string(argv[ai]) + ".cache";
                                NmAirCacheKey key{};
                                NmAirCompiledShader warm{};
                                if (nm_air_cache_compute_key(chips[0], &trial, &key) != NM_AIR_OK ||
                                    !std::memcmp(&last, &key, sizeof(key)) ||
                                    nm_air_cache_store(dir.c_str(), &key, &spec) < 0 ||
                                    nm_air_cache_load(dir.c_str(), chips[0], &key, &warm) != NM_AIR_CACHE_HIT ||
                                    warm.reflection.cs_pairing != mode) fail("packed cache identity");
                                last = key;
                                nm_air_shader_free(&warm);
                                trial.flags = (trial.flags & ~NM_AIR_FLAG_ALIAS_VARIANT) | NM_AIR_FLAG_ALIAS_SAFE;
                                NmAirCompiledShader safe{};
                                if (nm_air_compile(comp[0], &trial, &safe) != NM_AIR_OK ||
                                    safe.reflection.cs_pairing != mode || safe.reflection.cs_alias.reads)
                                    fail("wide safe alias variant");
                                nm_air_shader_free(&safe);
                            }
                            nm_air_shader_free(&spec);
                        }
                    }
                    if (!std::strcmp(d.name, "regroup_quad_vec")) {
                        // The standalone entry path does not run the pairing scan.
                        NmAirLinkedFunction fn{};
                        fn.symbol_name = d.name;
                        fn.metallib_bytes = lib.data();
                        fn.metallib_size = lib.size();
                        NmAirStitchArg inputs[] = {{1u, 0u}, {1u, 1u}};
                        NmAirStitchNode node{d.name, inputs, 2};
                        NmAirStitchGraph graph{"standalone_quad", &node, 1, 0, &fn, 1};
                        NmAirCompileRequest entry{};
                        entry.function_name = graph.symbol_name;
                        entry.flags = NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_ALLOW_FP16;
                        entry.stitched_functions = &graph;
                        entry.stitched_function_count = 1;
                        NmAirCompiledShader stitched{};
                        if (nm_air_compile(comp[0], &entry, &stitched) != NM_AIR_OK ||
                            !(stitched.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS) || stitched.reflection.cs_pairing)
                            fail("standalone quad reflection");
                        nm_air_shader_free(&stitched);
                    }
                    if (independent) {
                        auto fixed = req;
                        fixed.local_size_override[0] = 64;
                        fixed.local_size_override[1] = fixed.local_size_override[2] = 1;
                        NmAirCompiledShader spec{};
                        if (nm_air_compile(comp[0], &fixed, &spec) != NM_AIR_OK ||
                            (spec.reflection.flags & NM_AIR_REFL_CS_GROUP_INDEPENDENT))
                            fail("fixed local size cannot be regrouped");
                        nm_air_shader_free(&spec);
                    }
                }
                if (own && !std::strncmp(d.name, "array_", 6)) {
                    // Relative register addressing up to 64 words; larger arrays keep the tree of selects.
                    const bool relative = a.disasm_utf8 && std::strstr(a.disasm_utf8, "<a0.x");
                    if (relative != (std::strcmp(d.name, "array_large") != 0)) fail("local array addressing");
                    if (a.reflection.pvtmem_size_bytes) fail("a local array went to private memory");
                }
                // With both static proofs disabled, walk must use the range
                // guard even when the legacy force-ISAM experiment is set.
                const char *attr = std::getenv("NM_AIR_NO_ALIAS");
                const char *cfg = std::getenv("NM_AIR_NO_DIR_RO");
                const bool checkedWalk = !std::strcmp(d.name, "walk") && attr && attr[0] == '0' &&
                                         cfg && cfg[0] && cfg[0] != '0';
                if (own && (checkedWalk || !std::strncmp(d.name, "alias_", 6))) {
                    const auto &guard = a.reflection.cs_alias;
                    const bool bytes = !std::strcmp(d.name, "alias_bytes");
                    const char *small = std::getenv("NM_AIR_SMALL");
                    const bool oldBytes = bytes && small && small[0] == '0';
                    const bool fixed = !std::strcmp(d.name, "alias_fixed");
                    const bool unknown = oldBytes || !std::strcmp(d.name, "alias_unknown");
                    const bool atomic = !std::strcmp(d.name, "alias_atomic");
                    const uint32_t reads = unknown ? 0 : (bytes || fixed || atomic || checkedWalk ? 1 : 3);
                    const uint32_t writes = unknown ? 0 : (bytes || fixed || checkedWalk ? 2 : atomic ? 4 : 16);
                    if (guard.mode != NM_AIR_FLAG_ALIAS_VARIANT || guard.reads != reads || guard.writes != writes ||
                        guard.extent[0] != (fixed ? 8u : 0u) || guard.extent[1] != (fixed ? 4u : 0u))
                        fail("wrong guarded buffer masks or bounds");
                    NmAirCompileRequest safe = req;
                    safe.flags = (req.flags & ~NM_AIR_FLAG_ALIAS_VARIANT) | NM_AIR_FLAG_ALIAS_SAFE;
                    NmAirCompiledShader fallback{}, warm{};
                    if (nm_air_compile(comp[0], &safe, &fallback) != NM_AIR_OK ||
                        fallback.reflection.cs_alias.mode != NM_AIR_FLAG_ALIAS_SAFE ||
                        fallback.reflection.cs_alias.reads || fallback.reflection.cs_alias.writes)
                        fail("conservative variant");
                    if (!fixed && !unknown &&
                        (!a.disasm_utf8 || !std::strstr(a.disasm_utf8, "isam.v") ||
                         !fallback.disasm_utf8 || !std::strstr(fallback.disasm_utf8, bytes ? "ldg.a.u8" : "ldib.") ||
                         (bytes && !std::strstr(a.disasm_utf8, "(u32)(x)")) ||
                         std::strstr(fallback.disasm_utf8, "isam.v"))) fail("guarded versus safe load path");
                    const std::string dir = std::string(argv[ai]) + ".cache";
                    NmAirCacheKey fastKey{}, safeKey{};
                    if (nm_air_cache_compute_key(chips[0], &req, &fastKey) != NM_AIR_OK ||
                        nm_air_cache_compute_key(chips[0], &safe, &safeKey) != NM_AIR_OK ||
                        !std::memcmp(fastKey.bytes, safeKey.bytes, sizeof(fastKey.bytes)) ||
                        nm_air_cache_store(dir.c_str(), &fastKey, &a) < 0 ||
                        nm_air_cache_load(dir.c_str(), chips[0], &fastKey, &warm) != NM_AIR_CACHE_HIT ||
                        !(a.reflection.flags & NM_AIR_REFL_CS_GROUP_INDEPENDENT) ||
                        warm.reflection.flags != a.reflection.flags ||
                        std::memcmp(&warm.reflection.cs_alias, &guard, sizeof(guard)))
                        fail("alias cache key / disk record");
                    nm_air_shader_free(&warm);
                    nm_air_shader_free(&fallback);
                }
                if (own && !std::strcmp(d.name, "loop_buffer_views")) {
                    const auto &r = a.reflection;
                    const auto &g = r.cs_alias;
                    const char *mode = std::getenv("NM_AIR_CS_UNIFORM_LOADS");
                    const bool enabled = !mode || mode[0] != '0';
                    if (!r.cs_uniform_loads || !r.cs_divergent_loads ||
                        g.ubo_views != (enabled ? 1u : 0u) || g.ssbo_views != (enabled ? 2u : 0u) ||
                        g.view_slots != (enabled ? 0x30u : 0u) || r.pvtmem_size_bytes)
                        fail("mixed loop views or counts");
                    if (enabled && (!a.disasm_utf8 || !std::strstr(a.disasm_utf8, "ldc.u.offset0.4") ||
                                    !std::strstr(a.disasm_utf8, "isam.v.")))
                        fail("missing uniform or divergent load route");
                    auto ordinary = req;
                    ordinary.flags |= NM_AIR_FLAG_NO_VIEWS;
                    NmAirCompiledShader cached{};
                    NmAirCacheKey viewedKey{}, ordinaryKey{};
                    if (nm_air_compile(comp[0], &ordinary, &cached) != NM_AIR_OK ||
                        cached.reflection.cs_alias.mode != NM_AIR_FLAG_ALIAS_VARIANT ||
                        cached.reflection.cs_alias.view_slots ||
                        cached.reflection.cs_alias.reads != g.reads ||
                        !cached.disasm_utf8 || !std::strstr(cached.disasm_utf8, "isam.v") ||
                        nm_air_cache_compute_key(chips[0], &req, &viewedKey) != NM_AIR_OK ||
                        nm_air_cache_compute_key(chips[0], &ordinary, &ordinaryKey) != NM_AIR_OK ||
                        !std::memcmp(ordinaryKey.bytes, viewedKey.bytes, sizeof(ordinaryKey.bytes)))
                        fail("ordinary descriptors must keep cached reads and distinct cache keys");
                    nm_air_shader_free(&cached);
                    auto safe = req;
                    safe.flags = (safe.flags & ~NM_AIR_FLAG_ALIAS_VARIANT) | NM_AIR_FLAG_ALIAS_SAFE;
                    NmAirCompiledShader fallback{}, warm{};
                    if (nm_air_compile(comp[0], &safe, &fallback) != NM_AIR_OK ||
                        fallback.reflection.cs_alias.view_slots || fallback.reflection.cs_alias.reads)
                        fail("view fallback still needs a guard");
                    const std::string dir = std::string(argv[ai]) + ".cache";
                    NmAirCacheKey key{};
                    if (nm_air_cache_compute_key(chips[0], &req, &key) != NM_AIR_OK ||
                        nm_air_cache_store(dir.c_str(), &key, &a) < 0 ||
                        nm_air_cache_load(dir.c_str(), chips[0], &key, &warm) != NM_AIR_CACHE_HIT ||
                        std::memcmp(&warm.reflection.cs_alias, &g, sizeof(g)) ||
                        warm.reflection.cs_uniform_loads != r.cs_uniform_loads ||
                        warm.reflection.cs_divergent_loads != r.cs_divergent_loads)
                        fail("buffer view cache round trip");
                    nm_air_shader_free(&warm);
                    nm_air_shader_free(&fallback);
                }
                if (own && !std::strcmp(d.name, "deep_barrier")) {
                    // A829 allocates waves in pairs. The dynamic pipeline can run
                    // smaller groups, but the full 1024 threads need 16 waves.
                    const auto &r = a.reflection;
                    if (!(r.flags & NM_AIR_REFL_CS_HAS_BARRIER) || !r.max_waves ||
                        r.max_waves >= 16 || r.max_waves % 2) fail("barrier occupancy");
                    auto fixed = [&](uint32_t width) {
                        NmAirCompileRequest spec = req;
                        spec.local_size_override[0] = width;
                        spec.local_size_override[1] = spec.local_size_override[2] = 1;
                        NmAirCompiledShader result{};
                        const auto status = nm_air_compile(comp[0], &spec, &result);
                        nm_air_shader_free(&result);
                        return status;
                    };
                    if (fixed(1024) != NM_AIR_ERR_IR3_COMPILE_FAILED) fail("unsafe fixed group accepted");
                    if (fixed(128) != NM_AIR_OK) fail("valid group failed after rejected variant");
                }
                nm::mip::Layout tables{};
                for (uint32_t bi = 0; bi < a.reflection.binding_count; ++bi) {
                    const NmAirBinding &bd = a.reflection.bindings[bi];
                    if (bd.kind == NM_AIR_BIND_TEX_MIP_TABLE) {
                        if (d.stage != NM_AIR_STAGE_COMPUTE || bd.desc_set || bd.access != NM_AIR_ACCESS_WRITE ||
                            !tables.append(bd.metal_index, bd.desc_slot, bd.buffer_size)) fail("invalid mip table");
                        continue;
                    }
                    if (const char *what = not_filled_in(bd)) {
                        char why[160];
                        std::snprintf(why, sizeof(why), "the front end does not fill this %s: kind %u index %u set %u slot %u",
                                      what, bd.kind, bd.metal_index, bd.desc_set, bd.desc_slot);
                        fail(why);
                    }
                }
                if (own && !std::strcmp(d.name, "mip_indirect")) {
                    if (tables.count != 2 || tables.base[6] != 232 || tables.base[2] != 216)
                        fail("indirect mip store must not allocate a direct table");
                }
                if (own && !std::strcmp(d.name, "mip_stores")) {
                    if (tables.count != 4 || tables.base[3] != 232 || tables.base[0] != 216 ||
                        tables.base[65] != 200 || tables.base[7] != 1280 || tables.base[1] ||
                        tables.end() != 1296) fail("mip table order, reuse or size");
                }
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
        if (own && code.contains("grid_high_bit") && code.contains("grid_zero") &&
            code.at("grid_high_bit") == code.at("grid_zero")) {
            ++failures;
            std::fprintf(stderr, "FAIL: group 65536 folded away in grid_high_bit\n");
        }
        for (const auto &[name, bytes] : code) {
            const size_t base_len = name.size() > 5 ? name.size() - 5 : 0;
            if (name.compare(base_len, std::string::npos, "_same") != 0) continue;
            const auto other_way = code.find(name.substr(0, base_len));
            if (other_way != code.end() && other_way->second == bytes) continue;
            ++failures;
            std::fprintf(stderr, "FAIL %s: not the machine code of %s\n", name.c_str(), name.substr(0, base_len).c_str());
        }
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
