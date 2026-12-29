// SPDX-License-Identifier: BSD-2-Clause-Patent
// Run in separate processes with NM_AIR_NO_EARLY_DISCARD=1/0, NM_GPU_TIMESTAMPS=1.
// Controlled alpha-test workload. Three render targets, one masked out; output checked on the CPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <vector>
static NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 vert(uint i [[vertex_id]]) {
    return float4((i==1?3.f:-1.f), (i==2?3.f:-1.f), 0.5f, 1.f);
}
struct Out { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment Out alpha(float4 p [[position]], texture2d<float, access::read> t [[texture(0)]],
                   constant uint4 &params [[buffer(0)]]) {
    uint2 q=uint2(p.xy);
    float4 c=t.read(q);
    for (uint i=0;i<8;i++) c=c.zwxy+t.read((q+uint2(i*7,i*19))&params.xy);
    if (((q.x >> 6) & 3u) < params.z) discard_fragment();
    return {c,c.wzyx};
}
)";
int main() {
    @autoreleasepool {
        constexpr int W = 1024, H = 512, N = 6;
        auto d = MTLCreateSystemDefaultDevice();
        auto q = [d newCommandQueue];
        NSError *err = nil;
        auto lib = [d newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 1;
        }
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vert"];
        pd.fragmentFunction = [lib newFunctionWithName:@"alpha"];
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:W
                                                                    height:H
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead;
        auto input = [d newTextureWithDescriptor:td];
        if (!input)
            return 2;
        std::vector<uint32_t> px(W * H, 0x04030201);
        auto r = MTLRegionMake2D(0, 0, W, H);
        [input replaceRegion:r mipmapLevel:0 withBytes:px.data() bytesPerRow:W * 4];
        td.usage = MTLTextureUsageRenderTarget;
        for (int i = 0; i < 3; i++) {
            auto a = rp.colorAttachments[i];
            a.texture = [d newTextureWithDescriptor:td];
            if (!a.texture)
                return 3;
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            a.clearColor = MTLClearColorMake(0, 0, 0, 0);
            auto c = pd.colorAttachments[i];
            c.pixelFormat = td.pixelFormat;
            if (i == 2)
                c.writeMask = MTLColorWriteMaskNone;
            else {
                c.blendingEnabled = YES;
                c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = MTLBlendFactorOne;
            }
        }
        auto ps = [d newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!ps) {
            NSLog(@"%@", err);
            return 4;
        }
        for (unsigned k : {3u, 0u}) {
            std::vector<double> t;
            unsigned p[] = {W - 1, H - 1, k, 0};
            for (int j = 0; j < 61; j++)
                @autoreleasepool {
                    auto cb = [q commandBuffer];
                    auto enc = [cb renderCommandEncoderWithDescriptor:rp];
                    [enc setRenderPipelineState:ps];
                    [enc setFragmentTexture:input atIndex:0];
                    [enc setFragmentBytes:p length:sizeof(p) atIndex:0];
                    for (int n = 0; n < N; n++)
                        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                        return 5;
                    if (j >= 30)
                        t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / N);
                }
            unsigned bad = 0;
            // Eight swaps accumulate four copies of zwxy and five of xyzw.
            const unsigned v[] = {17, 26, 19, 28};
            for (int i = 0; i < 3; i++) {
                [rp.colorAttachments[i].texture getBytes:px.data() bytesPerRow:W * 4 fromRegion:r mipmapLevel:0];
                for (unsigned n = 0; n < W * H; n++) {
                    unsigned want = 0;
                    if (i != 2 && ((n >> 6) & 3) >= k)
                        for (int c = 0; c < 4; c++)
                            want |= N * v[i ? 3 - c : c] << (8 * c);
                    if (px[n] != want) {
                        if (!bad)
                            printf("i=%d n=%u got=%08x want=%08x\n", i, n, px[n], want);
                        bad++;
                    }
                }
            }
            std::sort(t.begin(), t.end());
            printf("discard_quarters=%u pixels=%u bad=%u us/draw=%.2f\n", k, W * H * 3, bad, t[t.size() / 2]);
            if (bad)
                return 6;
        }
    }
}
