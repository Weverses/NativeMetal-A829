// SPDX-License-Identifier: MIT
// All integer arithmetic is modulo 2^32, with an independent CPU reference.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>
using Pixel = std::array<uint32_t, 4>;
enum Op { Uniform, Varying, Mix, Eight, Taps, Filter };
struct Case {
    const char *name;
    Op op;
    unsigned offset, bytes, threads;
};
static constexpr unsigned Max = 0x7fff * 16, Count = 32768, Trips = 67;
static constexpr uint32_t Delta = 0x91e10da5;
static const Case cases[] = {
    {"uniform4", Uniform, 0, 4096, 256},
    {"varying4", Varying, 0, 4096, 256},
    {"mixed", Mix, 0, 4096, 128},
    {"uniform8", Eight, 0, 4096, 256},
    {"filter_tail", Filter, 0, 4096, 256},
    {"taps", Taps, 4, 4096, 128},
    {"uniform4", Uniform, 0, Max + 16, 128},
    {"uniform4", Uniform, 16, Max, 128},
    {"uniform4", Uniform, 32, 4096, 128},
    {"mixed", Mix, 16, Max + 16, 128},
};
static Pixel expected(const Case &c, unsigned i, const uint32_t *x, const uint32_t *t) {
    Pixel result{i, i + 1, i + 2, i + 3};
    for (unsigned k = 0; k < Trips; ++k) {
        auto step = [&](const uint32_t *p, unsigned j) {
            for (unsigned l = 0; l < 4; l++)
                result[l] = (result[l] ^ p[4 * (j & 255) + l]) + Delta;
        };
        if (c.op == Filter) {
            uint32_t v = x[k] * t[(i + k) & 1023];
            for (auto &a : result)
                a += v;
        } else if (c.op == Mix) {
            for (auto p : {x, t}) {
                step(p, k * 5 + i / c.threads);
                step(p, k * 5 + i);
            }
        } else {
            unsigned limit = c.op == Eight ? 8 : c.op == Taps ? 1 : 4;
            for (unsigned j = 0; j < limit; j++)
                step(c.op == Varying ? t : x, k * 5 + j + (c.op == Varying ? i : 0));
        }
    }
    return result;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2)
            return 2;
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        auto lib = src ? [dev newLibraryWithSource:src options:nil error:&err] : nil;
        if (!lib || !q) {
            NSLog(@"library/queue: %@", err);
            return 1;
        }
        auto table = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        auto output = [dev newBufferWithLength:Count * sizeof(Pixel) options:MTLResourceStorageModeShared];
        if (!table || !output)
            return 2;
        auto *t = (uint32_t *)table.contents;
        for (unsigned j = 0; j < 1024; j++)
            t[j] = (j + 29u) * 0x7feb352du;
        printf("device=%s; median GPU us\n", dev.name.UTF8String);
        NSMutableDictionary *pipes = [NSMutableDictionary dictionary];
        for (const auto &c : cases) {
            @autoreleasepool {
                auto name = [NSString stringWithUTF8String:c.name];
                id<MTLComputePipelineState> pipe = pipes[name];
                if (!pipe) {
                    auto fn = [lib newFunctionWithName:name];
                    if (!fn || !(pipe = [dev newComputePipelineStateWithFunction:fn error:&err])) {
                        NSLog(@"%@ pipeline: %@", name, err);
                        return 1;
                    }
                    pipes[name] = pipe;
                }
                auto input = [dev newBufferWithLength:c.offset + c.bytes options:MTLResourceStorageModeShared];
                if (!input)
                    return 2;
                auto *base = (uint32_t *)input.contents;
                for (unsigned j = 0; j < (c.offset + c.bytes) / 4; j++)
                    base[j] = (j + 13u) * 0x9e3779b9u;
                auto *x = base + c.offset / 4;
                memset(output.contents, 0, output.length);
                std::vector<double> times;
                for (unsigned run = 0; run < 7; run++) {
                    @autoreleasepool {
                        auto cb = [q commandBuffer];
                        auto enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pipe];
                        [enc setBuffer:input offset:c.offset atIndex:0];
                        [enc setBuffer:table offset:0 atIndex:1];
                        [enc setBuffer:output offset:0 atIndex:2];
                        [enc setBytes:&Trips length:4 atIndex:3];
                        for (int m = 0; m < 3; m++)
                            [enc dispatchThreads:MTLSizeMake(Count, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(c.threads, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            NSLog(@"%@ %@", name, cb.error);
                            return 1;
                        }
                        if (run >= 2)
                            times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / 3);
                    }
                }
                const Pixel *gpu = (const Pixel *)output.contents;
                for (unsigned i = 0; i < Count; i++) {
                    Pixel cpu = expected(c, i, x, t);
                    if (cpu != gpu[i]) {
                        for (unsigned l = 0; l < 4; l++)
                            if (cpu[l] != gpu[i][l])
                                fprintf(stderr, "FAIL %s off=%u range=%u i=%u.%u CPU=%08x GPU=%08x\n", c.name,
                                        c.offset, c.bytes, i, l, cpu[l], gpu[i][l]);
                        return 1;
                    }
                }
                std::sort(times.begin(), times.end());
                printf("PASS %-12s off=%2u bytes=%6u tg=%3u %9.3f us\n", c.name, c.offset, c.bytes, c.threads,
                       times[2]);
                fflush(stdout);
            }
        }
        return 0;
    }
}
