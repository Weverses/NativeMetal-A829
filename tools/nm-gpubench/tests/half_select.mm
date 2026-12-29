// SPDX-License-Identifier: BSD-2-Clause-Patent
// Same build and device wrapper as fetch_window.mm. Run in separate processes
// with NM_AIR_HALF_SELECT=0 and 1, NM_GPU_TIMESTAMPS=1.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
#define KERNEL(name) kernel void name(device const half4* a [[buffer(0)]], \
    device const half4* b [[buffer(1)]], device float4* dst [[buffer(2)]], \
    constant uint& n [[buffer(3)]], uint g [[thread_position_in_grid]])
KERNEL(half_lanes) {
    float4 s = 0;
    for (uint k = 0; k < n; ++k) {
        uint x = g + k * 7;
        float4 p = float4(a[x]), q = float4(b[x]);
        s += select(p, q, (uint4(x) * uint4(3,5,7,9) & uint4(8)) != 0);
    }
    dst[g] = s;
}
KERNEL(half_branch) {
    float4 s = 0;
    for (uint k = 0; k < n; ++k) {
        uint x = g + k * 7;
        float4 p = float4(a[x]), q = float4(b[x].wzyx);
        s += (x & 8) ? p : q;
    }
    dst[g] = s;
}
// The first widening has another FP32 consumer. Do not duplicate it.
KERNEL(half_shared) {
    float4 s = 0;
    for (uint k = 0; k < n; ++k) {
        uint x = g + k * 7;
        float4 p = float4(a[x]), q = float4(b[x]);
        s += ((x & 8) ? p : q) + p;
    }
    dst[g] = s;
}
)";

#ifdef NM_FETCH_SAVE_LIBRARY
// Mac-only compiler test input. No separate Xcode Metal toolchain required.
@protocol LibraryExport
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error;
@end
#endif

using Half4 = std::array<__fp16, 4>;
using Float4 = std::array<float, 4>;
constexpr unsigned Count = 65536, Trips = 63, Batch = 4, Runs = 9;
constexpr unsigned InputCount = Count + 7 * (Trips - 1);

int main(int argc, char **argv) {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&error];
        if (!queue || !lib) {
            NSLog(@"Metal setup failed: %@", error);
            return 1;
        }
#ifdef NM_FETCH_SAVE_LIBRARY
        if (argc != 2 || ![lib respondsToSelector:@selector(serializeToURL:error:)]) return 2;
        if (![(id<LibraryExport>)lib serializeToURL:[NSURL fileURLWithPath:@(argv[1])] error:&error]) {
            NSLog(@"Library export failed: %@", error);
            return 3;
        }
        return 0;
#endif
        auto a = [dev newBufferWithLength:InputCount * sizeof(Half4) options:MTLResourceStorageModeShared];
        auto b = [dev newBufferWithLength:InputCount * sizeof(Half4) options:MTLResourceStorageModeShared];
        auto out = [dev newBufferWithLength:(Count + 1) * sizeof(Float4) options:MTLResourceStorageModeShared];
        if (!a || !b || !out) return 4;
        auto *p = static_cast<Half4 *>(a.contents), *q = static_cast<Half4 *>(b.contents);
        // Dyadic values and sums are exact in FP32. Some sums are
        // deliberately not representable in FP16.
        uint32_t state = 501;
        auto sample = [&] {
            state = state * 1664525u + 1013904223u;
            return (float(state >> 20) - 2048.f) / 32.f;
        };
        for (unsigned i = 0; i < InputCount; ++i)
            for (unsigned c = 0; c < 4; ++c) {
                p[i][c] = sample();
                q[i][c] = sample();
            }
        for (NSString *name in @[@"half_lanes", @"half_branch", @"half_shared"]) {
            auto pipeline = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
            if (!pipeline) {
                NSLog(@"%@ pipeline failed: %@", name, error);
                return 5;
            }
            const bool lanes = [name isEqualToString:@"half_lanes"];
            const bool shared = [name isEqualToString:@"half_shared"];
            std::vector<Float4> expected(Count + 1);
            std::memset(&expected.back(), 0xa5, sizeof(Float4));
            for (unsigned i = 0; i < Count; ++i)
                for (unsigned k = 0; k < Trips; ++k)
                    for (unsigned c = 0; c < 4; ++c) {
                        unsigned x = i + 7 * k;
                        bool use_q = lanes ? ((x * (3 + c * 2)) & 8) != 0 : !(x & 8);
                        float v = use_q ? q[x][(lanes || shared) ? c : 3 - c] : p[x][c];
                        expected[i][c] += v + (shared ? float(p[x][c]) : 0.f);
                    }
            std::vector<double> times;
            for (unsigned step = 0; step <= Runs; ++step) @autoreleasepool {
                std::memset(out.contents, 0xa5, out.length);
                auto cb = [queue commandBuffer];
                auto e = [cb computeCommandEncoder];
                [e setComputePipelineState:pipeline];
                [e setBuffer:a offset:0 atIndex:0];
                [e setBuffer:b offset:0 atIndex:1];
                [e setBuffer:out offset:0 atIndex:2];
                [e setBytes:&Trips length:sizeof(Trips) atIndex:3];
                for (unsigned n = 0; n < Batch; ++n)
                    [e dispatchThreadgroups:MTLSizeMake(Count / 256, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"%@ dispatch failed: %@", name, cb.error);
                    return 6;
                }
                auto got = static_cast<const Float4 *>(out.contents);
                auto mismatch = std::mismatch(expected.begin(), expected.end(), got);
                if (mismatch.first != expected.end()) {
                    fprintf(stderr, "FAIL %s at vector %td\n", name.UTF8String, mismatch.first - expected.begin());
                    return 7;
                }
                double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / Batch;
                if (!(us > 0)) return 8;
                if (step) times.push_back(us);
            }
            std::sort(times.begin(), times.end());
            printf("PASS %s vectors=%u trips=%u median_us=%.3f samples=%u\n",
                   name.UTF8String, Count, Trips, times[Runs/2], Runs);
        }
    }
}
