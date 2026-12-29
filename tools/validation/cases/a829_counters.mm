// SPDX-License-Identifier: MIT
// Isolated OPD2515 driver only. Keep the work and both markers in one submission.
#include "../driver.h"
#include "../../../objc/NativeAdrenoMetalV2/NMV2A829Counters.h"
#include "../../../objc/NativeAdrenoMetalV2/nm_gpu_times.h"
#include <chrono>
#include <cstring>

static NSString *source = @R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void counter_work(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint x = i + 13u;
    for (uint j = 0; j < 32u; ++j)
        x = (x ^ (x >> 11u)) * 1664525u + 1013904223u;
    out[i] = x;
}
)MSL";

static bool readSample(id<MTLBuffer> b, NMV2A829CounterSample &s) {
    if (b.length != sizeof(s) || !b.contents) return false;
    std::memcpy(&s, b.contents, sizeof(s));
    for (auto value : s.unavailable)
        if (value != UINT64_MAX) return false;
    return s.timestamp && s.timestamp != UINT64_MAX && s.cpAlwaysCount && s.cpAlwaysCount != UINT64_MAX;
}

int main(int argc, char **argv) {
    const bool expectOff = argc == 2 && !std::strcmp(argv[1], "--expect-off");
    if (argc != 1 && !expectOff) return 64;
    @autoreleasepool {
        auto dev = localDevice();
        auto queue = [dev newCommandQueue];
        id<MTLCommandBuffer, NMV2A829CounterSampling> cb = (id)[queue commandBuffer];
        if (![cb respondsToSelector:@selector(nm_sampleA829Counters)]) {
            fprintf(stderr, "Missing A829 counter diagnostic in the loaded bundle\n");
            return 1;
        }
        auto before = [cb nm_sampleA829Counters];
        if (expectOff) {
            if (before || cb.error) return 2;
            puts("PASS A829 counter sampling disabled");
            return 0;
        }
        if (!before) {
            fprintf(stderr, "Sample rejected; check NM_A829_PERF_COUNTERS=1, NM_A840_PERFCTR and encoder tracking\n");
            return 3;
        }
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&error];
        auto fn = [lib newFunctionWithName:@"counter_work"];
        auto pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        constexpr unsigned count = 65536;
        auto out = [dev newBufferWithLength:count * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!pso || !out.contents) {
            NSLog(@"counter_work setup failed: %@", error);
            return 4;
        }
        std::memset(out.contents, 0, out.length);
        auto enc = [cb computeCommandEncoder];
        if (!enc || [cb nm_sampleA829Counters]) return 5;  // never inject inside an encoder
        [enc setComputePipelineState:pso];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(count / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        auto after = [cb nm_sampleA829Counters];
        if (!after) return 6;
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        [cb commit];
        [cb waitUntilCompleted];
        const double wall = std::chrono::duration<double>(Clock::now() - start).count();
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
            NSLog(@"counter_work failed: %@", cb.error);
            return 7;
        }
        const auto *data = static_cast<const uint32_t *>(out.contents);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t x = i + 13u;
            for (unsigned j = 0; j < 32; ++j)
                x = (x ^ (x >> 11)) * 1664525u + 1013904223u;
            if (data[i] != x) {
                fprintf(stderr, "word %u: %u, expected %u\n", i, data[i], x);
                return 8;
            }
        }
        NMV2A829CounterSample a{}, b{};
        const bool first = readSample(before, a), last = readSample(after, b);
        printf("timestamp=%llu..%llu cp_always_count=%llu..%llu\n",
               a.timestamp, b.timestamp, a.cpAlwaysCount, b.cpAlwaysCount);
        if (!first || !last || b.timestamp <= a.timestamp || b.cpAlwaysCount <= a.cpAlwaysCount) {
            fprintf(stderr, "Missing, reset or non-advancing A829 counter sample\n");
            return 9;
        }
        const uint64_t ticks = b.timestamp - a.timestamp;
        const double elapsed = ticks * kNmGpuCounterTick;
        if (elapsed > wall + 2 * kNmGpuCounterTick) {
            fprintf(stderr, "GPU interval %.6f s exceeds submission window %.6f s\n", elapsed, wall);
            return 10;
        }
        printf("PASS A829 counters checked=%u ticks=%llu gpu_us=%.3f cp_always_delta=%llu unavailable=9\n",
               count, ticks, elapsed * 1e6, b.cpAlwaysCount - a.cpAlwaysCount);
        return 0;
    }
}
