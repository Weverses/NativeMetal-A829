// SPDX-License-Identifier: BSD-2-Clause-Patent
// Fullscreen integer output: scrambled, masked bit reversals and runtime
// combinations of unknown bits. Compare all 128 bits/pixel to a CPU oracle.
// On OPD2515, build with tools/validation/build.py:compile_probes, set
// NM_GPU_TIMESTAMPS=1 and compare NM_AIR_NO_BITREV_FOLD=1 vs 0 in fresh
// processes. A cold run with NATIVE_METAL_LOG_LICM=1 reports BITREV-FOLD.
// --gather instead tests Tier-2 record addressing: NM_AIR_FS_GLOBAL_ADDR
// 0 vs 1, with NATIVE_METAL_LOG_W128=1 reporting FS-GLOBAL-ADDR.
// --cases checks a case map and rejects ambiguous defaults and mixed inputs.
// --loop and --loop-hot vary branch frequency without changing shaders.
// NM_AIR_FS_LOOP_PRESSURE 0 vs 1, NATIVE_METAL_LOG_W128=1: FS-LOOP-PRESSURE.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

fragment uint4 case_map(float4 pos [[position]], constant uint2 &p [[buffer(0)]]) {
    uint4 sum = uint4(uint(pos.x), uint(pos.y), p.y, 0);
    for (uint i = 0; i < p.x; ++i) {
        uint a = sum.x & 7, b = sum.y & 7;
        uint tag = a == 0 ? 13 : a == 1 ? 29 : a == 2 ? 11 : a == 3 ? 19 : 97;
        uint shared = a == 0 ? 23 : a == 1 ? 19 : a == 2 ? 23 : 11;
        uint other = a == 0 ? 11 : b == 1 ? 29 : a == 2 ? 13 : 97;
        uint fallback = a == 0 ? 17 : a == 1 ? 31 : a == 2 ? 3 : 17;
        sum.x += tag == 13 ? sum.z : tag == 29 ? 5 : tag == 11 ? 7 : tag == 19 ? sum.y : 3;
        sum.y = (sum.y >> 1) ^ (shared == 23 ? sum.x : 7);
        sum.z += other == 29 ? 13 : sum.x;
        sum.w ^= fallback == 17 ? sum.z : sum.y;
    }
    return sum;
}

struct Light { uint4 a, b, c, d, e, f, g, h; };
struct Grid {
    device const Light *lights [[id(0)]];
    device const uint *list [[id(1)]];
};
fragment uint4 gather_fields(float4 pos [[position]], constant Grid &grid [[buffer(0)]],
                             constant uint2 &p [[buffer(1)]]) {
    uint cell = (uint(pos.x) >> 3) + ((uint(pos.y) >> 3) << 6);
    uint4 sum = 0;
    for (uint i = 0; i < p.x; ++i) {
        uint m = grid.list[((cell << 4) + i + p.y) & 4095u] & 255u;
        device const Light &l = grid.lights[m];
        if (l.a.x & 1u) sum += (l.b + l.d) * (l.c + l.e) + l.f;
        else sum ^= l.a.xyzx + (l.g ^ l.h);
    }
    return sum;
}

// Only the x component of each tap is a loop invariant. Moving all these
// computations out of the conditional keeps many results alive at once.
fragment uint4 branch_taps(float4 pos [[position]], constant uint2 &p [[buffer(0)]],
                           device const uint4 *table [[buffer(1)]]) {
    uint4 sum = uint4(uint(pos.x), uint(pos.y), p.y, p.y >> 2);
    for (uint i = 0; i < p.x; ++i) {
        uint4 v = table[(sum.x + i) & 255];
        if ((v.y & 31u) == 0u) {
#pragma unroll
            for (uint j = 0; j < 20; ++j) {
                uint4 t = uint4(uint(pos.x), v.y, v.z, v.w) + j * 37u;
                uint4 h = (t * (17u + 4u * j)) ^ (t.xzyw >> (j % 13u + 2u));
                sum += (h ^ v.yxzw) * (v + j);
                sum ^= (sum.wyzx << 2) + v;
            }
        } else sum ^= v;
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

static Pixel case_oracle(unsigned x, unsigned y, unsigned seed, unsigned count) {
    Pixel v{x, y, seed, 0};
    for (unsigned i = 0; i < count; ++i) {
        const unsigned a = v[0] % 8, b = v[1] % 8;
        const unsigned increments[] = {v[2], 5, 7, v[1], 3, 3, 3, 3};
        v[0] += increments[a];
        v[1] = (v[1] >> 1) ^ ((a == 0 || a == 2) ? v[0] : 7);
        v[2] += a != 0 && b == 1 ? 13 : v[0];
        v[3] ^= a == 1 || a == 2 ? v[1] : v[2];
    }
    return v;
}

static Pixel gather(unsigned x, unsigned y, unsigned offset, unsigned count,
                    const Pixel *fields, const uint32_t *list) {
    unsigned cell = x / 8 + (y / 8) * 64;
    Pixel sum{};
    for (unsigned i = 0; i < count; ++i) {
        auto *l = fields + 8 * (list[(16 * cell + i + offset) % 4096] % 256);
        for (unsigned j = 0; j < 4; ++j) {
            if (l[0][0] & 1) sum[j] += (l[1][j] + l[3][j]) * (l[2][j] + l[4][j]) + l[5][j];
            else sum[j] ^= l[0][j % 3] + (l[6][j] ^ l[7][j]);
        }
    }
    return sum;
}

static Pixel loop_oracle(unsigned x, unsigned y, unsigned seed, unsigned count, const Pixel *table) {
    Pixel sum{x, y, seed, seed >> 2};
    for (unsigned i = 0; i < count; ++i) {
        const auto &v = table[(sum[0] + i) & 255];
        if (v[1] & 31) {
            for (unsigned k = 0; k < 4; ++k) sum[k] ^= v[k];
            continue;
        }
        for (unsigned j = 0; j < 20; ++j) {
            Pixel t{x, v[1], v[2], v[3]};
            for (auto &a : t) a += j * 37u;
            constexpr unsigned a[] = {0, 2, 1, 3}, b[] = {1, 0, 2, 3}, c[] = {3, 1, 2, 0};
            for (unsigned k = 0; k < 4; ++k) {
                unsigned h = (t[k] * (17u + 4u * j)) ^ (t[a[k]] >> (j % 13u + 2u));
                sum[k] += (h ^ v[b[k]]) * (v[k] + j);
            }
            auto prev = sum;
            for (unsigned k = 0; k < 4; ++k) sum[k] ^= (prev[c[k]] << 2) + v[k];
        }
    }
    return sum;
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
        bool records = argc == 2 && !std::strcmp(argv[1], "--gather");
        bool hot = argc == 2 && !std::strcmp(argv[1], "--loop-hot");
        bool loop = hot || (argc == 2 && !std::strcmp(argv[1], "--loop"));
        bool cases = argc == 2 && !std::strcmp(argv[1], "--cases");
        if (argc != 1 && !records && !loop && !cases) return 9;
        NSString *name = records ? @"gather_fields" : loop ? @"branch_taps" : cases ? @"case_map" : @"scrambled";
        pd.fragmentFunction = [lib newFunctionWithName:name];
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
        id<MTLBuffer> ab = nil, fields = nil, list = nil;
        if (records) {
            auto ae = [pd.fragmentFunction newArgumentEncoderWithBufferIndex:0];
            ab = [device newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
            fields = [device newBufferWithLength:256 * 8 * sizeof(Pixel) options:MTLResourceStorageModeShared];
            list = [device newBufferWithLength:4096 * 4 options:MTLResourceStorageModeShared];
            if (!ae || !ab || !fields || !list) return 10;
            [ae setArgumentBuffer:ab offset:0];
            [ae setBuffer:fields offset:0 atIndex:0];
            [ae setBuffer:list offset:0 atIndex:1];
            for (unsigned i = 0; i < 256 * 8; ++i)
                for (unsigned k = 0; k < 4; ++k)
                    static_cast<Pixel *>(fields.contents)[i][k] = ((i + 3) * 13331u + k) ^ (i / 8);
            for (unsigned i = 0; i < 4096; ++i)
                static_cast<uint32_t *>(list.contents)[i] = (i * 0x946531a3u) >> 15;
        }
        if (loop) {
            fields = [device newBufferWithLength:256 * sizeof(Pixel) options:MTLResourceStorageModeShared];
            if (!fields) return 10;
            auto *table = static_cast<Pixel *>(fields.contents);
            for (unsigned i = 0; i < 256; ++i)
                table[i] = {i * 511u + 63u, hot ? (i & 1u) : i, i * 7331u, (257u - i) * 1997u};
        }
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
            uint32_t params[] = {cases ? 48u : 7u, seed};
            if (records) {
                [enc setFragmentBuffer:ab offset:0 atIndex:0];
                [enc setFragmentBytes:params length:sizeof(params) atIndex:1];
                [enc useResource:fields usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [enc useResource:list usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            } else if (loop || cases) {
                [enc setFragmentBytes:params length:sizeof(params) atIndex:0];
                if (loop) [enc setFragmentBuffer:fields offset:0 atIndex:1];
            } else {
                [enc setFragmentBytes:&seed length:sizeof(seed) atIndex:0];
            }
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
                Pixel want;
                if (records)
                    want = gather(i % W, i / W, seed, params[0], static_cast<const Pixel *>(fields.contents),
                                  static_cast<const uint32_t *>(list.contents));
                else if (cases)
                    want = case_oracle(i % W, i / W, seed, params[0]);
                else if (loop)
                    want = loop_oracle(i % W, i / W, seed, params[0], static_cast<const Pixel *>(fields.contents));
                else
                    want = oracle(i % W, i / W, seed);
                if (pixels[i] != want) {
                    printf("FAIL seed=%08x pixel=%u,%u expected=%08x,%08x,%08x,%08x got=%08x,%08x,%08x,%08x\n",
                           seed, i % W, i / W, want[0], want[1], want[2], want[3],
                           pixels[i][0], pixels[i][1], pixels[i][2], pixels[i][3]);
                    return 6;
                }
            }
        }
        std::sort(times.begin(), times.end());
        printf("PASS %s pixels=%u median_us=%.3f samples=%u\n", hot ? "branch_taps_hot" : name.UTF8String,
               (Runs + 1) * W * H, times[Runs / 2], Runs);
    }
}
