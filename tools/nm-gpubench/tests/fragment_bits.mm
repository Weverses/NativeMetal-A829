// SPDX-License-Identifier: BSD-2-Clause-Patent
// Fullscreen integer output: scrambled, masked bit reversals and runtime
// combinations of unknown bits. Compare all 128 bits/pixel to a CPU oracle.
// On OPD2515, build with tools/validation/build.py:compile_probes, set
// NM_GPU_TIMESTAMPS=1 and compare NM_AIR_NO_BITREV_FOLD=1 vs 0 in fresh
// processes. A cold run with NATIVE_METAL_LOG_LICM=1 reports BITREV-FOLD.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifdef NM_FETCH_SAVE_LIBRARY
@protocol LibraryExport
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error;
@end
#endif

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 fullscreen(uint i [[vertex_id]]) {
    return float4(float2((i << 1) & 2, i & 2) * 2.f - 1.f, 0.f, 1.f);
}

uint tap(uint x) {
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x ^= 0x00103400u;
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
    return ((x & 0xfbu) << 24) | ((x & 0xff00) << 8) | ((x >> 8) & 0xff00) | ((x >> 24) & 0x3fu);
}

fragment uint4 scrambled(float4 pos [[position]], constant uint &seed [[buffer(0)]]) {
    uint off = (uint(pos.x) | seed) ^ (uint(pos.y) | (seed >> 7));
    uint4 sum = 0;
    for (uint i = 0; i < 8; ++i) {
        uint b = tap((off & ~112u) | (i << 4));
        sum += uint4(b, b >> 5, b ^ off, b * b);
    }
    return sum;
}
)";

using Pixel = std::array<uint32_t, 4>;
static Pixel oracle(unsigned x, unsigned y, unsigned seed) {
    uint32_t off = (x | seed) ^ (y | (seed >> 7));
    Pixel p{};
    for (unsigned i = 0; i < 8; ++i) {
        // Undo the pair swap on the scrambling mask, then reverse in one step.
        uint32_t t = ((off & ~112u) | (i << 4)) ^ 0x00203800u;
        uint32_t b = __builtin_bitreverse32(t) & 0xfbffff3fu;
        p[0] += b;
        p[1] += b >> 5;
        p[2] += b ^ off;
        p[3] += b * b;
    }
    return p;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:source options:nil error:&err];
        if (!queue || !lib) {
            NSLog(@"Metal setup: %@", err);
            return 1;
        }
#ifdef NM_FETCH_SAVE_LIBRARY
        if (argc != 2 || ![(id<LibraryExport>)lib serializeToURL:[NSURL fileURLWithPath:@(argv[1])] error:&err]) {
            NSLog(@"Metal export: %@", err);
            return 7;
        }
        return 0;
#endif
        constexpr unsigned W = 512, H = 256, Runs = 9, Draws = 4;
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"fullscreen"];
        pd.fragmentFunction = [lib newFunctionWithName:@"scrambled"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Uint;
        auto pipe = [device newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pipe) {
            NSLog(@"Pipeline: %@", err);
            return 2;
        }
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                         width:W height:H mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget;
        auto target = [device newTextureWithDescriptor:desc];
        auto output = [device newBufferWithLength:W * H * sizeof(Pixel) options:MTLResourceStorageModeShared];
        if (!target || !output) return 3;
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = target;
        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        std::vector<double> times;
        for (unsigned step = 0; step <= Runs; ++step) @autoreleasepool {
            uint32_t seed = step * 0x199307abu;
            auto cb = [queue commandBuffer];
            auto enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:pipe];
            [enc setFragmentBytes:&seed length:sizeof(seed) atIndex:0];
            for (unsigned i = 0; i < Draws; ++i)
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"Draw: %@", cb.error);
                return 4;
            }
            if (step) {
                double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / Draws;
                if (!(us > 0)) {
                    fprintf(stderr, "GPU timestamps unavailable; set NM_GPU_TIMESTAMPS=1\n");
                    return 8;
                }
                times.push_back(us);
            }
            auto readback = [queue commandBuffer];
            auto blit = [readback blitCommandEncoder];
            [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(W, H, 1) toBuffer:output destinationOffset:0
                  destinationBytesPerRow:W * sizeof(Pixel) destinationBytesPerImage:W * H * sizeof(Pixel)];
            [blit endEncoding];
            [readback commit];
            [readback waitUntilCompleted];
            if (readback.status != MTLCommandBufferStatusCompleted) return 5;
            auto pixels = static_cast<const Pixel *>(output.contents);
            for (unsigned i = 0; i < W * H; ++i) {
                auto want = oracle(i % W, i / W, seed);
                if (pixels[i] != want) {
                    printf("FAIL seed=%08x pixel=%u,%u expected=%08x,%08x,%08x,%08x got=%08x,%08x,%08x,%08x\n",
                           seed, i % W, i / W, want[0], want[1], want[2], want[3],
                           pixels[i][0], pixels[i][1], pixels[i][2], pixels[i][3]);
                    return 6;
                }
            }
        }
        std::sort(times.begin(), times.end());
        printf("PASS scrambled pixels=%u median_us=%.3f samples=%u\n", (Runs + 1) * W * H, times[Runs / 2], Runs);
    }
}
