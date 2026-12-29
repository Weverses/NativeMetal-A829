// SPDX-License-Identifier: BSD-2-Clause-Patent
// Compare actual low-draw restores, an unchanged depth attachment and a depth-writing
// control. Seed in a separate submission. Check the whole color/depth image on GPU
// against a CPU oracle, including pixels outside the measured strips.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "pm4_a8xx/pm4_a8xx_cabi.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float value; };
vertex V vs(uint i [[vertex_id]], constant float4& rect [[buffer(0)]]) {
    return {float4(2.0f*((i&1) ? rect.y : rect.x)-1.0f, (i&2) ? 1.f : -1.f, rect.z, 1.f), rect.w};
}
fragment half4 fs(V v [[stage_in]]) {return half4(v.value, 0.5h, 0.25h, 1.h);}
kernel void inspect(texture2d<half,access::read> color [[texture(0)]],
                    depth2d<float,access::read> z [[texture(1)]],
                    device uint *dst [[buffer(0)]],uint2 p [[thread_position_in_grid]]) {
    half4 c = color.read(p);
    dst[p.y*color.get_width()+p.x] = uint(c.x*8.h) | (uint(c.y*8.h)<<8) | (uint(z.read(p)*8.f)<<16);
}
)";

static bool complete(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return true;
    NSLog(@"submission: %@", cb.error);
    return false;
}

static bool run(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib,
                const char *name, unsigned draws, bool writable, bool large) {
    const unsigned w = large ? 3840 : 2560, h = large ? 2160 : 1440;
    auto fmt = large ? MTLPixelFormatRG16Float : MTLPixelFormatRGBA16Float;
    auto texture = [&](MTLPixelFormat f) {
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        return [dev newTextureWithDescriptor:td];
    };
    auto color = texture(fmt);
    auto depth = texture(MTLPixelFormatDepth32Float);
    auto pipeline = [MTLRenderPipelineDescriptor new];
    pipeline.vertexFunction = [lib newFunctionWithName:@"vs"];
    pipeline.fragmentFunction = [lib newFunctionWithName:@"fs"];
    pipeline.colorAttachments[0].pixelFormat = fmt;
    pipeline.depthAttachmentPixelFormat = depth.pixelFormat;
    NSError *err = nil;
    auto pso = [dev newRenderPipelineStateWithDescriptor:pipeline error:&err];
    auto check = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inspect"] error:&err];
    if (!color || !depth || !pso || !check) { NSLog(@"pipeline: %@", err); return false; }
    auto ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual;
    ds.depthWriteEnabled = YES;
    auto writing = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO;
    auto reading = [dev newDepthStencilStateWithDescriptor:ds];
    if (!writing || !reading) return false;

    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    auto ca = rp.colorAttachments[0];
    ca.texture = color;
    ca.loadAction = MTLLoadActionClear;
    ca.storeAction = MTLStoreActionStore;
    ca.clearColor = MTLClearColorMake(.125, .5, .25, 1);
    auto za = rp.depthAttachment;
    za.texture = depth;
    za.loadAction = MTLLoadActionClear;
    za.storeAction = MTLStoreActionStore;
    za.clearDepth = .75;
    auto draw = [](id<MTLRenderCommandEncoder> e, float a, float b, float z, float v) {
        const float rect[] = {a,b,z,v};
        [e setVertexBytes:rect length:sizeof(rect) atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    };
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:pso];
    [e setDepthStencilState:writing];
    draw(e,0,.25,.25,.25);
    [e endEncoding];
    if (!complete(cb)) return false;

    // The 4K case overwrites all color with a far background and never
    // modifies depth. Its store action still preserves depth for readback.
    ca.loadAction = large ? MTLLoadActionDontCare : MTLLoadActionLoad;
    za.loadAction = MTLLoadActionLoad;
    std::vector<double> samples;
    NmPm4PassEmitStats before{}, after{};
#ifdef MTLCreateSystemDefaultDevice
    auto stats = (decltype(&nm_pm4_a8xx_get_pass_emit_stats))dlsym(bundleLib,"nm_pm4_a8xx_get_pass_emit_stats");
    if (!stats) return false;
    stats(&before);
#endif
    for (unsigned i = 0; i < 9; ++i) @autoreleasepool {
        auto pass = [q commandBuffer];
        auto enc = [pass renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        [enc setDepthStencilState:writable ? writing : reading];
        [enc setViewport:{0,0,double(w),double(h),0,1}];
        if (large) draw(enc,0,1,.125,.25);
        const unsigned n = draws - unsigned(large);
        for (unsigned j = 0; j < n; ++j)
            draw(enc, .75f * j/n, .75f * (j+1)/n, .5f, .75f);
        [enc endEncoding];
        if (!complete(pass)) return false;
        const double us = 1e6*(pass.GPUEndTime-pass.GPUStartTime);
        if (!(us > 0)) return false;
        if (i>=2) samples.push_back(us);
    }
#ifdef MTLCreateSystemDefaultDevice
    stats(&after);
#endif
    auto dst = [dev newBufferWithLength:size_t(w)*h*4 options:MTLResourceStorageModeShared];
    if (!dst) return false;
    auto read = [q commandBuffer];
    auto ce = [read computeCommandEncoder];
    [ce setComputePipelineState:check];
    [ce setTexture:color atIndex:0];
    [ce setTexture:depth atIndex:1];
    [ce setBuffer:dst offset:0 atIndex:0];
    [ce dispatchThreadgroups:MTLSizeMake(w/16,h/16,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
    [ce endEncoding];
    if (!complete(read)) return false;
    auto pixels = (const uint32_t *)dst.contents;
    for (unsigned p=0; p<w*h; ++p) {
        const unsigned x = p%w;
        const unsigned r = x<w/4 ? 2 : x<3*w/4 ? 6 : large ? 2 : 1;
        const unsigned z = x<w/4 ? 2 : (writable && x<3*w/4) ? 4 : 6;
        const unsigned expected = r | (4u<<8) | (z<<16);
        if (pixels[p] != expected) {
            fprintf(stderr,"FAIL %s at %u,%u: %08x expected %08x\n",name,x,p/w,pixels[p],expected);
            return false;
        }
    }
    std::sort(samples.begin(), samples.end());
    printf("PASS %s %ux%u draws=%u pixels=%u gmem=%llu sysmem=%llu median_us=%.3f\n",name,w,h,draws,w*h,
        (unsigned long long)(after.gmem_emitted-before.gmem_emitted),
        (unsigned long long)(after.sysmem_emitted-before.sysmem_emitted),samples[3]);
    return true;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!q || !lib) { NSLog(@"setup: %@",err); return 1; }
        if (argc != 2) return 2;
        if (!strcmp(argv[1],"restore"))
            return run(dev,q,lib,"restore",9,true,false) && run(dev,q,lib,"wide",4,false,true) ? 0 : 3;
        if (!strcmp(argv[1],"depth"))
            return run(dev,q,lib,"readonly",24,false,false) && run(dev,q,lib,"writing",24,true,false) ? 0 : 4;
        return 2;
    }
}
