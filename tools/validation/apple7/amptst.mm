#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        if (!d)
            return 1;
        NSError *err = nil;
#define CHECK(x)                                                                                           \
    if (!(x)) {                                                                                            \
        NSLog(@"failed %s: %@", #x, err);                                                                  \
        return 2;                                                                                          \
    }
        auto lib = [d newLibraryWithSource:@R"msl(
#include <metal_stdlib>
using namespace metal;
struct V {float4 p [[position]];uint layer [[render_target_array_index]]; float data [[flat]];};
vertex V amplify(uint i [[vertex_id]], ushort a [[amplification_id]]) {
 return {float4(float2(i==1?3:-1,i==2?3:-1),0,1),0u,float(a)+1.0f};
}
fragment half4 colorize(V f [[stage_in]], uint s [[sample_id]]) {return half4(f.data,half(s),0,1);}
)msl" options:nil error:&err];
        CHECK(lib);
        constexpr int W = 67, H = 35, L = 8;
        CHECK([d supportsVertexAmplificationCount:L]);
        const auto fmt = MTLPixelFormatRGBA16Float;
        auto t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                    width:W
                                                                   height:H
                                                                mipmapped:NO];
        t.textureType = MTLTextureType2DArray;
        t.arrayLength = L;
        t.usage = MTLTextureUsageRenderTarget;
        t.storageMode = MTLStorageModeShared;
        auto dst = [d newTextureWithDescriptor:t];
        CHECK(dst);
        t.textureType = MTLTextureType2DMultisampleArray;
        t.sampleCount = 4;
        t.storageMode = MTLStorageModePrivate;
        auto ms = [d newTextureWithDescriptor:t];
        CHECK(ms);
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"amplify"];
        pd.rasterSampleCount = 4;
        pd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        pd.maxVertexAmplificationCount = L;
        pd.colorAttachments[0].pixelFormat = fmt;
        pd.fragmentFunction = [lib newFunctionWithName:@"colorize"];
        auto paint = [d newRenderPipelineStateWithDescriptor:pd error:&err];
        CHECK(paint);
        auto desc = [MTLRenderPassDescriptor renderPassDescriptor];
        desc.renderTargetArrayLength = L;
        auto att = desc.colorAttachments[0];
        att.texture = ms;
        att.resolveTexture = dst;
        att.loadAction = MTLLoadActionClear;
        att.storeAction = MTLStoreActionMultisampleResolve;
        auto q = [d newCommandQueue];
        auto cb = [q commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:desc];
        CHECK(enc);
        MTLVertexAmplificationViewMapping m[L] = {};
        for (int i = 0; i < L; i++)
            m[i].renderTargetArrayIndexOffset = L - 1 - i;
        [enc setRenderPipelineState:paint];
        [enc setVertexAmplificationCount:L viewMappings:m];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        err = cb.error;
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        int bad = 0;
        printf("%s %dx%dx%d, MSAA4", d.name.UTF8String, W, H, L);
        for (int i = 0; i < L; i++) {
            _Float16 data[H * W][4];
            [dst getBytes:data
                  bytesPerRow:W * 8
                bytesPerImage:H * W * 8
                   fromRegion:MTLRegionMake2D(0, 0, W, H)
                  mipmapLevel:0
                        slice:i];
            for (auto &p : data)
                if (p[0] != L - i || p[1] != 1.5f || p[2] != 0 || p[3] != 1)
                    ++bad;
            printf(" (%g,%g)", (double)data[0][0], (double)data[0][1]);
        }
        printf(" correct=%d/%d\n", W * H * L - bad, W * H * L);
        return bad != 0;
    }
}
