#include "../driver.h"
#include "air_to_nir/air_to_nir_cabi.h"
#include <chrono>
#include <fstream>
#include <sys/resource.h>
#include <vector>
#define USE(fn)                                                                                                   \
    auto fn = reinterpret_cast<decltype(&::fn)>(dlsym(bundleLib, #fn));                                           \
    if (!fn)                                                                                                      \
    return 30
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2)
            return 2;
        id<MTLDevice> dev = localDevice();
        USE(nm_air_compiler_create);
        USE(nm_air_compiler_destroy);
        USE(nm_air_metallib_list_functions);
        USE(nm_air_metallib_free_functions);
        USE(nm_air_metallib_list_function_constants);
        USE(nm_air_metallib_free_function_constants);
        USE(nm_air_compile);
        USE(nm_air_shader_free);
        NmAirCompiler *compiler = nullptr;
        if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_829, &compiler) != 0)
            return 4;
        double dur = 0;
        int total = 0, ok = 0;
        using clock = std::chrono::steady_clock;
        for (int i = 1; i < argc; ++i) {
            std::ifstream f(argv[i], std::ios::binary);
            const std::vector<uint8_t> lib((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            NmAirFunctionDesc *fns = nullptr;
            uint32_t n = 0;
            if (lib.empty() || nm_air_metallib_list_functions(lib.data(), lib.size(), 0, &fns, &n) != NM_AIR_OK) {
                fprintf(stderr, "missing %s\n", argv[i]);
                return 5;
            }
            for (uint32_t j = 0; j < n; ++j) {
                const auto &d = fns[j];
                if (d.stage > NM_AIR_STAGE_COMPUTE)
                    continue;
                ++total;
                NmAirCompileRequest req{};
                req.metallib_bytes = lib.data();
                req.metallib_size = lib.size();
                req.function_name = d.name;
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_TIER2_ARGBUF;
                if (d.stage == NM_AIR_STAGE_COMPUTE)
                    req.flags |= NM_AIR_FLAG_ALIAS_VARIANT;
                if (d.stage == NM_AIR_STAGE_FRAGMENT)
                    req.flags |= NM_AIR_FLAG_FS_DESC_SET_1;
                std::vector<NmAirFuncConstValue> fcs;
                NmAirFuncConstInfo *info = nullptr;
                uint32_t num = 0;
                if (nm_air_metallib_list_function_constants(lib.data(), lib.size(), d.name, &info, &num) ==
                    NM_AIR_OK) {
                    for (uint32_t k = 0; k < num; ++k) {
                        NmAirFuncConstValue v{};
                        v.index = info[k].index;
                        v.type = info[k].type;
                        v.data[0] = 1;
                        fcs.push_back(v);
                    }
                    nm_air_metallib_free_function_constants(info);
                }
                req.func_constants = fcs.empty() ? nullptr : fcs.data();
                req.func_constant_count = fcs.size();
                NmAirCompiledShader result{};
                auto t = clock::now();
                int rc = nm_air_compile(compiler, &req, &result);
                dur += std::chrono::duration<double, std::milli>(clock::now() - t).count();
                if (!rc) {
                    ++ok;
                    if (!result.ir3_bytes || !result.ir3_byte_count) return 7;
                } else
                    fprintf(stderr, "REFUSED %s %d %s\n", argv[i], rc, d.name);
                nm_air_shader_free(&result);
            }
            nm_air_metallib_free_functions(fns);
        }
        struct rusage mem;
        getrusage(RUSAGE_SELF, &mem);
        printf("total=%d compiled=%d peak_bytes=%ld compile_ms=%.2f\n", total, ok, mem.ru_maxrss, dur);
        nm_air_compiler_destroy(compiler);
        return (!ok || !dev) ? 6 : 0;
    }
}
