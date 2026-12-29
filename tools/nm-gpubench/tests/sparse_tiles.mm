// SPDX-License-Identifier: BSD-2-Clause-Patent
// Build like mrt_feedback.mm. On A829 use NM_A830_MEMORYLESS_RT=1 for both runs
// (marks side-effect-free pipelines), then compare NATIVE_METAL_A829_GMEM_COST=0/1.
// The first HW-VSC diagnostic reports the measured pass's tile count.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

int main() {
    @autoreleasepool {
        constexpr unsigned w = 2560, h = 1440, edge = 64, draws = 24, runs = 9;
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 11;
        auto q = [dev newCommandQueue];
        uint64_t (*vsc)() = nullptr;
#ifdef MTLCreateSystemDefaultDevice
        vsc = (uint64_t (*)())dlsym(bundleLib, "nm_pm4_a8xx_get_hw_vsc_passes");
        if (!vsc) return 12;
#endif
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 vert(uint i [[vertex_id]]) {
    return float4(float2(i & 1, i >> 1) * 2.0 - 1.0, 0.5, 1.0);
}
fragment half4 frag(float4 pos [[position]]) {
    return half4(1, pos.x > 1280.0f, pos.y > 720.0f, 1);
}
)" options:nil error:&err];
        if (!lib) { NSLog(@"%@", err); return 13; }
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vert"];
        pd.fragmentFunction = [lib newFunctionWithName:@"frag"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        auto pipeline = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pipeline) { NSLog(@"%@", err); return 14; }
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:w height:h mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        auto tex = [dev newTextureWithDescriptor:td];
        auto read = [dev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
        if (!q || !tex || !read) return 15;
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        auto color = rp.colorAttachments[0];
        color.texture = tex;
        color.storeAction = MTLStoreActionStore;
        color.loadAction = MTLLoadActionClear;
        color.clearColor = MTLClearColorMake(0, 0, 1, 1);
        const auto submit = [](id<MTLCommandBuffer> cb) {
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusCompleted) return true;
            NSLog(@"%@", cb.error);
            return false;
        };
        auto init = [q commandBuffer];
        [[init renderCommandEncoderWithDescriptor:rp] endEncoding];
        if (!submit(init)) return 16;
        color.loadAction = MTLLoadActionLoad;
        const auto before = vsc ? vsc() : 0;
        std::vector<double> times;
        for (unsigned r = 0; r < runs; ++r) @autoreleasepool {
            auto cb = [q commandBuffer];
            auto enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:pipeline];
            for (unsigned d = 0; d < draws; ++d) {
                [enc setScissorRect:{(d & 1) ? w - edge : 0, (d & 2) ? h - edge : 0, edge, edge}];
                [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            }
            [enc endEncoding];
            const auto t = std::chrono::steady_clock::now();
            if (!submit(cb)) return 17;
            if (r >= 2)
                times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        }
        const auto used = vsc ? vsc() - before : 0;
        auto cb = [q commandBuffer];
        auto bl = [cb blitCommandEncoder];
        [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(w, h, 1) toBuffer:read destinationOffset:0
      destinationBytesPerRow:w * 4 destinationBytesPerImage:w * h * 4];
        [bl endEncoding];
        if (!submit(cb) || !read.contents) return 18;
        unsigned wrong = 0;
        auto p = static_cast<const uint8_t *>(read.contents);
        for (unsigned y = 0; y < h; ++y)
            for (unsigned x = 0; x < w; ++x, p += 4) {
                const bool corner = (x < edge || x >= w - edge) && (y < edge || y >= h - edge);
                if (p[0] != (corner ? 255 : 0) || p[1] != (corner && x >= w - edge ? 255 : 0) ||
                    p[2] != (!corner || y >= h - edge ? 255 : 0) || p[3] != 255) ++wrong;
            }
        std::sort(times.begin(), times.end());
        printf("sparse-tiles %ux%u draws=%u median=%.3f ms min=%.3f max=%.3f wrong=%u vsc=%llu/%u\n",
               w, h, draws, times[times.size()/2], times.front(), times.back(), wrong, (unsigned long long)used, runs);
        return wrong || (vsc && used != runs) ? 1 : 0;
    }
}
