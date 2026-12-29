// SPDX-License-Identifier: BSD-2-Clause-Patent
// xcrun clang++ -isysroot "$(xcrun --show-sdk-path)" -std=c++20 -O2 -fobjc-arc -arch arm64e -mmacosx-version-min=15.0 -framework Metal -framework Foundation \
//   -Ischema/include -Icpp/pm4-a740/include -Icpp/pm4-a8xx/include tools/nm-gpubench/tests/fbd_reuse.mm -o fbd_reuse
// codesign -f -s - --pagesize 4096 fbd_reuse
// Run in separate processes: NATIVE_METAL_FORCE_SYSMEM=1 NATIVE_METAL_A829_FBD_REUSE=0 (then 1) ./fbd_reuse
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "pm4_a8xx/pm4_a8xx_cabi.h"
#include <algorithm>
#include <chrono>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <vector>

// As in nm-gpubench's PassProbe, look in locally loaded plug-ins too.
template<typename Fn> static Fn counter(const char *name) {
    void *p = dlsym(RTLD_DEFAULT, name);
    for (uint32_t i = 0, n = _dyld_image_count(); !p && i < n; ++i) {
        const char *img = _dyld_get_image_name(i);
        if (!img) continue;
        if (void *h = dlopen(img, RTLD_LAZY | RTLD_NOLOAD)) {
            p = dlsym(h, name);
            dlclose(h);
        }
    }
    return reinterpret_cast<Fn>(p);
}

static bool submit(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return true;
    NSLog(@"submit: %@", cb.error);
    return false;
}

int main() {
    @autoreleasepool {
        constexpr unsigned w = 1024, h = 768, stripes = 256, mrt = 6, frames = 14, warm = 3;
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        if (!q) return 2;
        NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 vert(uint i [[vertex_id]]) {
    constexpr float2 p[] = {float2(-1,-1), float2(3,-1), float2(-1,3)};
    return float4(p[i], 0.5, 1.0);
}
struct Six {
    half4 a [[color(0)]]; half4 b [[color(1)]]; half4 c [[color(2)]];
    half4 d [[color(3)]]; half4 e [[color(4)]]; half4 f [[color(5)]];
};
fragment Six seed(float4 pos [[position]], constant uint& frame [[buffer(0)]]) {
    uint2 p = uint2(pos.xy);
    half4 v = half4((p.x >> 3) & 1, (p.y >> 2) & 1, frame & 1, 1);
    return {v, v.wwww, v.wxyz, v.zxyw, v.yzxw, v.xzyw};
}
struct Output { half4 b [[color(1)]]; };
fragment Output copy0(half4 v [[color(0)]]) { return {v}; }
fragment Output feed1(half4 v [[color(1)]]) { return {half4(v.y, v.x, 1.0h - v.z, v.w)}; }
)";
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { NSLog(@"library: %@", err); return 3; }
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vert"];
        for (unsigned i = 0; i < mrt; ++i) {
            auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                         width:w height:h mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            auto a = rp.colorAttachments[i];
            a.texture = [dev newTextureWithDescriptor:td];
            if (!a.texture) return 4;
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            pd.colorAttachments[i].pixelFormat = td.pixelFormat;
        }
        id<MTLRenderPipelineState> pipes[3];
        NSArray *names = @[@"seed", @"copy0", @"feed1"];
        for (unsigned i = 0; i < 3; ++i) {
            pd.fragmentFunction = [lib newFunctionWithName:names[i]];
            pipes[i] = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
            if (!pipes[i]) { NSLog(@"pipeline %@: %@", names[i], err); return 5; }
        }
        auto buf = [dev newBufferWithLength:w*h*4 options:MTLResourceStorageModeShared];
        if (!buf.contents) return 6;
        auto stats = counter<decltype(&nm_pm4_a8xx_get_a840_fb_fetch_drain)>("nm_pm4_a8xx_get_a840_fb_fetch_drain");
        auto syncs = counter<decltype(&nm_pm4_a8xx_get_a840_fast_sync_barriers)>("nm_pm4_a8xx_get_a840_fast_sync_barriers");
        const uint64_t before = syncs ? syncs() : 0;
        NmPm4A840FbFetchDrainStats start{}, end{};
        if (stats) stats(&start);
        std::vector<double> times;
        unsigned wrong = 0;
        for (unsigned frame = 0; frame < frames; ++frame) @autoreleasepool {
            auto cb = [q commandBuffer];
            auto enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:pipes[0]];
            [enc setFragmentBytes:&frame length:sizeof(frame) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            // First 256 reads of an immutable attachment, then 256 genuine RAW feedback draws.
            for (unsigned i = 1; i <= 2; ++i) {
                [enc setRenderPipelineState:pipes[i]];
                if (i == 2)
                    [enc memoryBarrierWithScope:MTLBarrierScopeRenderTargets
                                    afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
                for (unsigned y = 0; y < h; y += h / stripes) {
                    [enc setScissorRect:{0, y, w, h / stripes}];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
            }
            [enc endEncoding];
            auto t = std::chrono::steady_clock::now();
            if (!submit(cb)) return 7;
            if (frame >= warm)
                times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t).count());

            auto read = [q commandBuffer];
            auto blit = [read blitCommandEncoder];
            [blit copyFromTexture:rp.colorAttachments[1].texture sourceSlice:0 sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf
                destinationOffset:0 destinationBytesPerRow:w*4 destinationBytesPerImage:w*h*4];
            [blit endEncoding];
            if (!submit(read)) return 8;
            auto pixel = static_cast<const uint8_t *>(buf.contents);
            for (unsigned y = 0; y < h; ++y)
                for (unsigned x = 0; x < w; ++x, pixel += 4)
                    if (pixel[0] != 255 * ((y >> 2) & 1) || pixel[1] != 255 * ((x >> 3) & 1) ||
                        pixel[2] != 255 * (1 - (frame & 1)) || pixel[3] != 255) ++wrong;
        }
        std::sort(times.begin(), times.end());
        printf("mrt=%u draws=%u frames=%u submit_wait_ms median=%.3f min=%.3f max=%.3f wrong=%u/%u ",
               mrt, 1+2*stripes, frames, times[times.size()/2], times.front(), times.back(), wrong, w*h*frames);
        if (stats) {
            stats(&end);
            printf("mode=%u fetches=%llu drains=%llu", end.mode, (unsigned long long)(end.fetch_draws-start.fetch_draws),
                   (unsigned long long)(end.drained_draws-start.drained_draws));
            if (syncs) printf(" fastsync=%llu", (unsigned long long)(syncs() - before));
            puts("");
        } else {
            puts("counters=unavailable");
        }
        return wrong ? 1 : 0;
    }
}
