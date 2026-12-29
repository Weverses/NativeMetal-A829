// SPDX-License-Identifier: BSD-2-Clause-Patent
// Build as Objective-C++ (C++20, ARC, -O2) with Foundation and Metal, for the tablet ABI.
// Run on a tablet with NativeMetal. The first pipeline writes four attachments
// with a depth test. A second reads attachment zero and writes attachment one;
// the third reads and writes attachment one. Verify the latter over the entire image.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

// --depth-prefix: two visible distances, then fully hidden geometry, then
// equality-tested fetches at both distances. Test both conventions for Z.
// --indexed-depth: long geometry pass with 512 triangles per draw.
static int run(id<MTLDevice> dev, bool prefix, bool reverse, bool indexed) {
    @autoreleasepool {
        constexpr int mrt = 4, draws = 256, layers = 3, steps = 128;
        const unsigned w = indexed ? 1920 : 1024, h = indexed ? 1080 : 768;
        const int hidden = indexed ? 128 : 32;
        // Cover the same image with independently indexed triangles. Keep the
        // projected coordinates exact so equal-depth feedback tests every pixel.
        std::vector<uint16_t> ids;
        id<MTLBuffer> indices = nil;
        if (indexed) {
            for (unsigned y = 0; y < 16; ++y)
                for (unsigned x = 0; x < 16; ++x)
                    for (unsigned offset : {0, 1, 17, 1, 18, 17})
                        ids.push_back(y * 17 + x + offset);
            indices = [dev newBufferWithBytes:ids.data() length:ids.size() * sizeof(uint16_t)
                                       options:MTLResourceStorageModeShared];
            if (!indices) return 24;
        }
        uint64_t (*lrzPasses)() = nullptr;
#ifdef MTLCreateSystemDefaultDevice
        // The tablet validation harness supplies the handle of the isolated driver.
        lrzPasses = (uint64_t (*)())dlsym(bundleLib, "nm_pm4_a8xx_get_a840_lrz_passes");
        if (!lrzPasses) return 22;
#endif
        auto q = [dev newCommandQueue];
        NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
struct V {float4 p [[position]]; float2 uv;};
vertex V vert(uint i [[vertex_id]],constant uint4& param [[buffer(0)]]) {
  constexpr float2 corner[]={float2(0,0),float2(1,0),float2(0,1),float2(1,0),float2(1,1),float2(0,1)};
  uint tile=(i/6 + param.x*param.y);
  float2 a = (float2(tile%param.z,tile/param.z)+corner[i%6])/float2(param.z,param.w);
  return {float4(a*2.0-1.0,0.5,1.0),a};
}
vertex V depthVert(uint i [[vertex_id]],constant float2& param [[buffer(0)]]) {
  float2 a = float2(i & 1, i >> 1);
  return {float4(a*2.0-1.0,param.x,1.0),float2(param.y,a.y)};
}
vertex V gridVert(uint i [[vertex_id]],constant float2& param [[buffer(0)]]) {
  float2 a = float2(i % 17, i / 17) * (1.f/16);
  return {float4(a*2.0-1.0,param.x,1.0),float2(param.y,a.y)};
}
struct O {half4 a [[color(0)]];half4 b [[color(1)]];half4 c [[color(2)]];half4 d [[color(3)]];};
fragment O frag(V v [[stage_in]]) {
  half4 x=half4(v.uv.x,v.uv.y,0.5,1.0);
  return {x,x.wzyx,x.zwxy,x.yzxw};
}
struct F {half4 q [[color(1)]];};
fragment F copy0(half4 src [[color(0)]]) {return {src};}
fragment F feed(half4 src [[color(1)]]) {return {half4(src.y,src.x,1.0h-src.z,src.w)};}
)";
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 12;
        }
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:indexed ? @"gridVert" : prefix ? @"depthVert" : @"vert"];
        pd.fragmentFunction = [lib newFunctionWithName:@"frag"];
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        for (int i = 0; i <= mrt; i++) {
            auto fmt = i == mrt ? MTLPixelFormatDepth32Float : MTLPixelFormatRGBA8Unorm;
            auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModePrivate;
            auto tex = [dev newTextureWithDescriptor:td];
            if (!tex)
                return 14;
            if (i == mrt) {
                pd.depthAttachmentPixelFormat = fmt;
                auto a = rp.depthAttachment;
                a.texture = tex;
                a.loadAction = MTLLoadActionClear;
                a.clearDepth = reverse ? 0 : 1;
                a.storeAction = MTLStoreActionStore;
            } else {
                pd.colorAttachments[i].pixelFormat = fmt;
                auto a = rp.colorAttachments[i];
                a.texture = tex;
                a.loadAction = MTLLoadActionClear;
                a.storeAction = MTLStoreActionStore;
            }
        }
        auto pipeline = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pipeline) {
            NSLog(@"%@", err);
            return 15;
        }
        pd.fragmentFunction = [lib newFunctionWithName:@"copy0"];
        auto copy = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!copy) {
            NSLog(@"%@", err);
            return 18;
        }
        pd.fragmentFunction = [lib newFunctionWithName:@"feed"];
        auto feedback = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!feedback) {
            NSLog(@"%@", err);
            return 19;
        }
        auto ds = [MTLDepthStencilDescriptor new];
        ds.depthCompareFunction = reverse ? MTLCompareFunctionGreater : MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        auto depth = [dev newDepthStencilStateWithDescriptor:ds];
        ds.depthCompareFunction = MTLCompareFunctionEqual;
        ds.depthWriteEnabled = NO;
        auto equal = [dev newDepthStencilStateWithDescriptor:ds];
        if (!depth || !equal) return 21;
        const uint64_t before = lrzPasses ? lrzPasses() : 0;
        std::vector<double> times;
        for (int rep = 0; rep < 9; rep++)
            @autoreleasepool {
                auto cb = [q commandBuffer];
                auto enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc setRenderPipelineState:pipeline];
                [enc setDepthStencilState:depth];
                [enc setViewport:{0, 0, (double)w, (double)h, 0, 1}];
                if (prefix) {
                    auto draw = [&](float z, float red) {
                        float param[] = {reverse ? 1.f - z : z, red};
                        [enc setVertexBytes:param length:sizeof(param) atIndex:0];
                        if (indexed)
                            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ids.size()
                                indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:0];
                        else
                            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                    };
                    [enc setScissorRect:{0, 0, w / 2, h}];
                    draw(.25f, .25f);
                    [enc setScissorRect:{0, 0, w, h}];
                    draw(.75f, .75f);
                    for (int i = 0; i < hidden; ++i) draw(.875f, 1.f);
                    [enc setDepthStencilState:equal];
                    [enc setRenderPipelineState:copy];
                    draw(.25f, 0.f);
                    draw(.75f, 0.f);
                    [enc setRenderPipelineState:feedback];
                    draw(.25f, 0.f);
                    draw(.75f, 0.f);
                } else {
                    for (int z = 0; z < layers; z++)
                        for (int i = 0; i < draws; i++) {
                            uint32_t a[] = {(uint32_t)i, (uint32_t)steps, (uint32_t)steps, (uint32_t)draws};
                            [enc setVertexBytes:a length:sizeof(a) atIndex:0];
                            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 * steps];
                        }
                    [enc setDepthStencilState:equal];
                    uint32_t full[] = {0, 1, 1, 1};
                    [enc setVertexBytes:full length:sizeof(full) atIndex:0];
                    [enc setRenderPipelineState:copy];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                    [enc setRenderPipelineState:feedback];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                }
                [enc endEncoding];
                auto t = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"%@", cb.error);
                    return 16;
                }
                if (rep >= 2)
                    times.push_back(
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
            }
        const uint64_t used = lrzPasses ? lrzPasses() - before : 0;
        auto buf = [dev newBufferWithLength:(size_t)w * h * 4 options:MTLResourceStorageModeShared];
        auto cb = [q commandBuffer];
        auto bl = [cb blitCommandEncoder];
        [bl copyFromTexture:rp.colorAttachments[1].texture
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(w, h, 1)
                            toBuffer:buf
                   destinationOffset:0
              destinationBytesPerRow:w * 4
            destinationBytesPerImage:w * h * 4];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            return 17;
        int wrong = 0;
        auto p = (uint8_t *)buf.contents;
        if (!p)
            return 20;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++, p += 4) {
                const double red = prefix ? (x < w / 2 ? .25 : .75) : (x + .5) / w;
                if (fabs(p[1] - 255.0 * red) > 1.1 || fabs(p[0] - 255.0 * (1 - (y + .5) / h)) > 1.1 ||
                    abs(p[2] - 128) > 1 || p[3] != 255)
                    wrong++;
            }
        std::sort(times.begin(), times.end());
        if (prefix) {
            printf("depth-prefix %s %dx%d hidden=%d median=%.3f ms min=%.3f max=%.3f wrong=%d",
                   reverse ? "greater" : "less", w, h, hidden, times[3], times.front(), times.back(), wrong);
            if (lrzPasses) printf(" lrz=%llu/9", (unsigned long long)used);
            puts("");
            return wrong ? 1 : 0;
        }
        if (lrzPasses) {
            printf("long MRT: lrz=%llu/9\n", (unsigned long long)used);
            if (used) return 23;
        }
        printf("%dx%d mrt=%d draws=%d layers=%d steps=%d median=%.3f ms min=%.3f max=%.3f wrong=%d\n", w, h, mrt,
               draws, layers, steps, times[3], times.front(), times.back(), wrong);
        return wrong ? 1 : 0;
    }
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        const bool indexed = argc == 2 && !std::strcmp(argv[1], "--indexed-depth");
        const bool prefix = indexed || (argc == 2 && !std::strcmp(argv[1], "--depth-prefix"));
        if (argc != 1 && !prefix) return 2;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 11;
        int rc = run(dev, prefix, false, indexed);
        return prefix && !rc ? run(dev, true, true, indexed) : rc;
    }
}
