// SPDX-License-Identifier: BSD-2-Clause-Patent
// A829 ABBA: NM_AIR_GUARDED_WINDOWS=0/1/1/0, identical bundle, caches off.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <vector>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Table { uint count; uint stride[8]; uint tail; };
struct Args { constant Table *ptr [[id(0)]]; };

kernel void march(constant Args &args [[buffer(0)]], constant uint &offset [[buffer(1)]],
                  texture2d<uint, access::read> src [[texture(0)]],
                  texture2d<uint, access::write> dst [[texture(1)]],
                  uint2 g [[thread_position_in_grid]]) {
    constant Table *t = (constant Table *)((constant uchar *)args.ptr + offset);
    uint n = t->count, x = g.x + 256 * g.y;
    if ((x & 7u) == 0u) { dst.write(uint4(n), g); return; }
    uint seed = t->tail ^ x;
    for (uint i = 0; i < n; i++) {
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            if (!(seed & 15u)) break;
            uint y = seed + t->stride[k];
            seed = src.read(uint2(y & 255u, (y >> 8) & 127u)).x ^ (seed >> 3);
        }
        seed += x + i;
    }
    dst.write(uint4(seed), g);
}
)";
#ifdef NM_FETCH_SAVE_LIBRARY
@protocol LibraryExport
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error;
@end
#endif

int main(int argc, char **argv) {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&error];
        if (!lib || !queue) { NSLog(@"Metal: %@", error); return 1; }
#ifdef NM_FETCH_SAVE_LIBRARY
        if (argc != 2 || ![lib respondsToSelector:@selector(serializeToURL:error:)]) return 2;
        return [(id<LibraryExport>)lib serializeToURL:[NSURL fileURLWithPath:@(argv[1])] error:&error] ? 0 : 3;
#endif
        auto fn = [lib newFunctionWithName:@"march"];
        auto pipe = [dev newComputePipelineStateWithFunction:fn error:&error];
        if (!pipe) { NSLog(@"Pipeline: %@", error); return 4; }
        auto ae = [fn newArgumentEncoderWithBufferIndex:0];
        auto ab = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
        auto table = [dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
        constexpr unsigned W = 256, H = 128;
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                       width:W height:H mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        auto src = [dev newTextureWithDescriptor:desc];
        desc.usage = MTLTextureUsageShaderWrite;
        auto dst = [dev newTextureWithDescriptor:desc];
        if (!ae || !ab || !table || !src || !dst) return 5;
        [ae setArgumentBuffer:ab offset:0];
        [ae setBuffer:table offset:0 atIndex:0];
        auto region = MTLRegionMake2D(0, 0, W, H);
        std::vector<uint32_t> pixels(W * H), got(W * H);
        for (unsigned i = 0; i < W * H; ++i) pixels[i] = (i + 1) * 0x377c527bu;
        [src replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:W * 4];
        for (unsigned n : {0u, 1u, 32u}) {
            const uint32_t offset = n > 1 ? 256 : 0;
            auto *p = (uint32_t *)table.contents + offset / 4;
            p[0] = n;
            for (unsigned i = 1; i < 10; ++i) p[i] = (i + n) * 0x2175b291u;
            std::vector<double> times;
            // A single dispatch can finish before the GPU has left its idle frequency.
            constexpr unsigned samples = 81;
            const unsigned repeats = n > 1 ? 8 : 1;
            const auto start = [NSProcessInfo processInfo].systemUptime;
            do {
                @autoreleasepool {
                    auto cb = [queue commandBuffer];
                    auto e = [cb computeCommandEncoder];
                    [e setComputePipelineState:pipe];
                    [e setBuffer:ab offset:0 atIndex:0];
                    [e setBytes:&offset length:4 atIndex:1];
                    [e useResource:table usage:MTLResourceUsageRead];
                    [e setTexture:src atIndex:0];
                    [e setTexture:dst atIndex:1];
                    for (unsigned r = 0; r < repeats; ++r)
                        [e dispatchThreadgroups:MTLSizeMake(W / 16, H / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"Dispatch: %@", cb.error); return 6; }
                    if (n > 1 && [NSProcessInfo processInfo].systemUptime - start > 1.2)
                        times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats);
                }
            } while (n > 1 && times.size() < samples);
            [dst getBytes:got.data() bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            for (unsigned x = 0; x < W * H; ++x) {
                uint32_t seed = p[9] ^ x;
                for (unsigned i = 0; i < n; ++i) {
                    for (unsigned k = 0; k < 8 && (seed & 15u); ++k)
                        seed = pixels[(seed + p[k + 1]) & (W * H - 1)] ^ (seed >> 3);
                    seed += x + i;
                }
                const uint32_t want = (x & 7) ? seed : n;
                if (got[x] != want) {
                    fprintf(stderr, "FAIL trips=%u x=%u got=%x want=%x\n", n, x, got[x], want);
                    return 7;
                }
            }
            printf("PASS trips=%u offset=%u pixels=%u", n, offset, W * H);
            if (!times.empty()) {
                std::sort(times.begin(), times.end());
                if (times.front() <= 0) return 8;
                printf(" median_us=%.2f p10_us=%.2f p90_us=%.2f",
                       times[samples / 2], times[samples / 10], times[samples * 9 / 10]);
            }
            puts("");
        }
    }
}
