// SPDX-License-Identifier: BSD-2-Clause-Patent
// Build with -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal.
// On OPD2515 add -include tools/validation/driver.h -framework IOKit and set
// OPD_BUNDLE, NM_GPU_TIMESTAMPS=1 and NM_AIR_FETCH_WINDOW=0 or 1 per process.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef NM_FETCH_SAVE_LIBRARY
// Mac-only test build. Export the same AIR the runtime Metal compiler
// produced, without depending on an extra Xcode Metal toolchain.
@protocol LibraryExport
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error;
@end
#endif

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
// Four circular autocorrelation lags. Keep the entire neighborhood in SSA;
// an early fetch has to compete with partial results for registers.
#define CORRELATE(n,read) \
    float4 acc[4]={}; \
    for (uint k=0; k<p.z; ++k) { \
        float4 v[n]; \
        for (uint j=0; j<n; ++j) v[j]=read; \
        for (uint j=0; j<n; ++j) \
            for (uint r=0; r<4; ++r) acc[r]=fma(v[j],v[(r+j+1)%n],acc[r]); \
    } \
    for (uint r=0; r<4; ++r) out[(g.y*4+r)*p.w+g.x]=acc[r];

kernel void tex_lags(texture2d<float, access::read> in [[texture(0)]],
                     device float4* out [[buffer(1)]], constant uint4& p [[buffer(2)]],
                     uint2 g [[thread_position_in_grid]]) {
    CORRELATE(20,in.read(uint2((g.x+j*7+k*13)&p.x,(g.y+k)&p.y)))
}
kernel void buf_lags(device const float4* in [[buffer(0)]],
                     device float4* out [[buffer(1)]], constant uint4& p [[buffer(2)]],
                     uint2 g [[thread_position_in_grid]]) {
    CORRELATE(20,in[((g.y+k)&p.y)*(p.x+1)+((g.x+j*7+k*13)&p.x)])
}
// A shorter neighborhood: the alternative saves instructions but no waits.
kernel void buf_control(device const float4* in [[buffer(0)]],
                        device float4* out [[buffer(1)]], constant uint4& p [[buffer(2)]],
                        uint2 g [[thread_position_in_grid]]) {
    CORRELATE(16,in[((g.y+k)&p.y)*(p.x+1)+((g.x+j*7+k*13)&p.x)])
}
)";

using Pixel = std::array<float, 4>;
constexpr unsigned W = 256, H = 128, Trips = 7, Count = W * H;
constexpr unsigned Batch = 4, Runs = 9;

int main(int argc, char **argv) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        NSError *err = nil;
        auto library = [device newLibraryWithSource:source options:nil error:&err];
        if (!queue || !library) {
            NSLog(@"Metal setup failed: %@", err);
            return 1;
        }
#ifdef NM_FETCH_SAVE_LIBRARY
        if (argc != 2 || ![library respondsToSelector:@selector(serializeToURL:error:)]) return 7;
        if (![(id<LibraryExport>)library serializeToURL:[NSURL fileURLWithPath:@(argv[1])] error:&err]) {
            NSLog(@"Metal library export failed: %@", err);
            return 8;
        }
        return 0;
#endif
        auto input = [device newBufferWithLength:Count * sizeof(Pixel) options:MTLResourceStorageModeShared];
        auto output = [device newBufferWithLength:(Count * 4 + 1) * sizeof(Pixel) options:MTLResourceStorageModeShared];
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                     width:W height:H mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        auto texture = [device newTextureWithDescriptor:desc];
        if (!input || !output || !texture) return 2;
        auto pixels = static_cast<Pixel *>(input.contents);
        uint32_t state = 37;
        for (unsigned i = 0; i < Count; ++i) {
            for (float &f : pixels[i]) {
                state = state * 1664525 + 1013904223;
                f = float(state >> 27) - 16;
            }
        }
        [texture replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0
                     withBytes:pixels bytesPerRow:W * sizeof(Pixel)];
        for (NSString *name in @[@"tex_lags", @"buf_lags", @"buf_control"]) {
            const unsigned taps = [name isEqualToString:@"buf_control"] ? 16 : 20;
            // Integer products and every partial sum fit exactly in FP32.
            // Include the guard pixel and verify after every timed command buffer.
            std::vector<Pixel> expected(Count * 4 + 1);
            std::memset(&expected.back(), 0xa5, sizeof(Pixel));
            for (unsigned y = 0; y < H; ++y)
                for (unsigned x = 0; x < W; ++x)
                    for (unsigned k = 0; k < Trips; ++k) {
                        auto at = [&](unsigned i) -> const Pixel & {
                            return pixels[((y + k) % H) * W + (x + 7 * (i % taps) + 13 * k) % W];
                        };
                        for (unsigned lag = 1; lag <= 4; ++lag) {
                            auto &sum = expected[(4 * y + lag - 1) * W + x];
                            for (unsigned j = 0; j < taps; ++j)
                                for (unsigned c = 0; c < 4; ++c)
                                    sum[c] += at(j)[c] * at(j + lag)[c];
                        }
                    }
            auto pipe = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&err];
            if (!pipe) {
                NSLog(@"%@ pipeline: %@", name, err);
                return 3;
            }
            std::vector<double> samples;
            for (unsigned step = 0; step <= Runs; ++step) @autoreleasepool {
                std::memset(output.contents, 0xa5, output.length);
                auto cb = [queue commandBuffer];
                auto encoder = [cb computeCommandEncoder];
                [encoder setComputePipelineState:pipe];
                if ([name isEqualToString:@"tex_lags"]) [encoder setTexture:texture atIndex:0];
                else [encoder setBuffer:input offset:0 atIndex:0];
                [encoder setBuffer:output offset:0 atIndex:1];
                const unsigned params[] = {W - 1, H - 1, Trips, W};
                [encoder setBytes:params length:sizeof(params) atIndex:2];
                for (unsigned i = 0; i < Batch; ++i)
                    [encoder dispatchThreadgroups:MTLSizeMake(W / 16, H / 16, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [encoder endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"%@ dispatch: %@", name, cb.error);
                    return 4;
                }
                auto got = static_cast<const Pixel *>(output.contents);
                auto bad = std::mismatch(expected.begin(), expected.end(), got);
                if (bad.first != expected.end()) {
                    fprintf(stderr, "%s mismatch at pixel %td\n", name.UTF8String, bad.first - expected.begin());
                    return 5;
                }
                double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / Batch;
                if (!(us > 0)) {
                    fprintf(stderr, "GPU timestamps unavailable; set NM_GPU_TIMESTAMPS=1\n");
                    return 6;
                }
                if (step) samples.push_back(us);
            }
            std::sort(samples.begin(), samples.end());
            printf("PASS %s pixels=%u groups=16x8 tpg=16x16 median_us=%.3f samples=%u\n",
                   name.UTF8String, 4 * Count, samples[Runs / 2], Runs);
        }
    }
}
