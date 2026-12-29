// SPDX-License-Identifier: BSD-2-Clause-Patent
// Build like half_select.mm. Compare NM_AIR_CONST_WINDOWS=0/1.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <vector>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Params { uint4 lo, a, b, c, d, hi; };
struct Args { constant Params *table [[id(0)]]; };
kernel void window(constant Args &args [[buffer(0)]], constant uint &offset [[buffer(1)]],
                   texture2d<uint, access::write> dst [[texture(0)]],
                   uint2 g [[thread_position_in_grid]]) {
    constant Params *p = (constant Params *)((constant uchar *)args.table + offset);
    uint seed = p->lo.x ^ (g.y*256 + g.x), last = p->hi.w;
    uint n = p->lo.y;
    if (seed & 4) { dst.write(uint4(seed + last), g); return; }
    for (uint k = 0; k < n; ++k) {
        if (seed & 1) seed = seed * p->a.y + p->b.x;
        else seed = (seed ^ p->c.z) + p->d.w;
        seed ^= seed >> 9;
    }
    dst.write(uint4(seed ^ last), g);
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
        NSError *err = nil;
#ifdef NM_FETCH_SAVE_LIBRARY
        // Compiler-only negative controls. Keep the device oracle's library
        // and its bindings unchanged, even when testing an older driver.
        source = [source stringByAppendingString:@R"(
struct DeviceArgs { device const Params *table [[id(0)]]; };
#define CASE(name, Type, Addr, lastValue, before, after, early, guarded) \
kernel void name(constant Type &args [[buffer(0)]], constant uint &offset [[buffer(1)]], \
                 texture2d<uint, access::write> dst [[texture(0)]], device uint *sink [[buffer(2)]], \
                 uint2 g [[thread_position_in_grid]]) { \
    Addr Params *p = (Addr Params *)((Addr uchar *)args.table + offset); \
    uint seed = p->lo.x ^ (g.y * 256 + g.x), last = lastValue, n = p->lo.y; \
    before; \
    if (seed & 4) { dst.write(uint4(seed + (early)), g); return; } \
    guarded; \
    for (uint k = 0; k < n; ++k) { \
        if (seed & 1) seed = seed * p->a.y + p->b.x; \
        else seed = (seed ^ p->c.z) + p->d.w; \
        seed ^= seed >> 9; \
    } \
    after; \
    dst.write(uint4(seed ^ last), g); \
}
#define NEGATIVE(name, Type, Addr, lastValue, before, after) \
    CASE(name, Type, Addr, lastValue, before, after, last, )
NEGATIVE(outside, Args, constant, p->lo.z, , )
NEGATIVE(prior_store, Args, constant, p->hi.w, dst.write(uint4(seed + last), g), )
NEGATIVE(shifted, Args, constant, p->hi.w,
         p = (constant Params *)((constant uchar *)args.table + (offset >> 1)), )
NEGATIVE(as1, DeviceArgs, device const, p->hi.w, , )
NEGATIVE(writable, Args, constant, p->hi.w, , sink[g.y * 256 + g.x] = seed)
NEGATIVE(barrier, Args, constant, p->hi.w, threadgroup_barrier(mem_flags::mem_device), )
CASE(guarded_window, Args, constant, 0, , , last, last = p->hi.w)
CASE(sibling, Args, constant, 0, , , p->hi.w, )
CASE(guarded_store, Args, constant, 0, , , last, last = p->hi.w; dst.write(uint4(seed + last), g))
CASE(guarded_offset, Args, constant, 0, , , last,
     last = p->hi.w; p = (constant Params *)((constant uchar *)args.table + (offset >> 1)))
CASE(guarded_device, DeviceArgs, device const, 0, , , last, last = p->hi.w)
)"];
#endif
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!lib || !queue) { NSLog(@"Metal: %@", err); return 1; }
#ifdef NM_FETCH_SAVE_LIBRARY
        if (argc != 2 || ![lib respondsToSelector:@selector(serializeToURL:error:)]) return 2;
        return [(id<LibraryExport>)lib serializeToURL:[NSURL fileURLWithPath:@(argv[1])] error:&err] ? 0 : 3;
#endif
        auto fn = [lib newFunctionWithName:@"window"];
        auto pipe = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pipe) { NSLog(@"Pipeline: %@", err); return 4; }
        auto ae = [fn newArgumentEncoderWithBufferIndex:0];
        auto ab = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
        auto params = [dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
        constexpr unsigned W = 256, H = 128;
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                    width:W height:H mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderWrite;
        auto out = [dev newTextureWithDescriptor:desc];
        if (!ae || !ab || !params || !out) return 5;
        [ae setArgumentBuffer:ab offset:0];
        [ae setBuffer:params offset:0 atIndex:0];
        std::vector<uint32_t> got(W * H);
        for (unsigned n : {0u, 1u, 17u, 63u}) @autoreleasepool {
            const unsigned offset = n & 2 ? 256 : 0;
            auto *p = (uint32_t *)params.contents + offset / 4;
            for (uint32_t i = 0; i < 24; ++i) p[i] = 0x2175b291u * (i + n + 1);
            p[1] = n;
            auto cb = [queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:pipe];
            [e setBuffer:ab offset:0 atIndex:0];
            [e setBytes:&offset length:4 atIndex:1];
            [e useResource:params usage:MTLResourceUsageRead];
            [e setTexture:out atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(W / 16, H / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"Dispatch: %@", cb.error); return 6; }
            [out getBytes:got.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            for (unsigned i = 0; i < W * H; ++i) {
                uint32_t seed = p[0] ^ i;
                if (seed & 4) seed += p[23];
                else {
                    for (unsigned k = 0; k < n; ++k) {
                        seed = seed & 1 ? seed * p[5] + p[8] : (seed ^ p[14]) + p[19];
                        seed ^= seed >> 9;
                    }
                    seed ^= p[23];
                }
                if (got[i] != seed) {
                    fprintf(stderr, "FAIL n=%u i=%u got=%x want=%x\n", n, i, got[i], seed);
                    return 7;
                }
            }
            printf("PASS window trips=%u offset=%u pixels=%u\n", n, offset, W * H);
        }
    }
}
