#include "../driver.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>
using Clock = std::chrono::steady_clock;
static NSString *msl = @R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void step(device const uint* src [[buffer(0)]],device uint* dst [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    dst[i]=src[i]*3u+7u;
}
)MSL";
int main() {
    @autoreleasepool {
        auto dev = localDevice();
        auto count = (uint64_t (*)())dlsym(bundleLib, "nm_pm4_a8xx_get_a840_fast_sync_barriers");
        if (!count)
            return 1;
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:msl options:nil error:&error];
        auto pipeline = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"step"] error:&error];
        if (!pipeline) {
            NSLog(@"%@", error);
            return 2;
        }
        auto queue = [dev newCommandQueue];
        constexpr unsigned N = 4096, steps = 48;
        id<MTLBuffer> buffers[] = {[dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared],
                                   [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared]};
        if (!queue || !buffers[0] || !buffers[1])
            return 3;
        for (int mode = 0; mode < 2; mode++) {
            std::vector<double> times;
            uint64_t before = count();
            for (unsigned trial = 0; trial < 140; trial++)
                @autoreleasepool {
                    auto ptr = (uint32_t *)buffers[0].contents;
                    for (unsigned i = 0; i < N; i++)
                        ptr[i] = trial * 101 + i;
                    auto t = Clock::now();
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pipeline];
                    for (unsigned j = 0; j < steps; j++) {
                        if (j && mode)
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setBuffer:buffers[j % 2] offset:0 atIndex:0];
                        [enc setBuffer:buffers[1 - j % 2] offset:0 atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double us = std::chrono::duration<double, std::micro>(Clock::now() - t).count();
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        NSLog(@"%@", cb.error);
                        return 4;
                    }
                    for (uint32_t i = 0; i < N; i++) {
                        uint32_t want = trial * 101 + i;
                        for (unsigned j = 0; j < steps; j++)
                            want = want * 3u + 7u;
                        if (ptr[i] != want) {
                            fprintf(stderr, "wrong mode=%d trial=%u word=%u got=%u want=%u\n", mode, trial, i,
                                    ptr[i], want);
                            return 5;
                        }
                    }
                    if (trial >= 20)
                        times.push_back(us);
                }
            std::sort(times.begin(), times.end());
            printf("mode=%s p50_us=%.3f p95_us=%.3f calls=%llu checked=%u\n", mode ? "scope" : "serial", times[59],
                   times[113], count() - before, 140 * N);
        }
        return 0;
    }
}
