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
struct Col { half4 v [[color(0)]]; };
vertex float4 fullscreen(uint i [[vertex_id]]) {
 return float4(float2(i==1?3:-1,i==2?3:-1),0,1);
}
fragment half4 paint(uint s [[sample_id]]) {return half4(half(s+1),0,0,1);}
kernel void combine(imageblock<Col, imageblock_layout_implicit> block,
                    ushort2 p [[thread_position_in_threadgroup]]) {
 Col c;
 c.v=half4(block.read(p,0,imageblock_data_rate::sample).v.x,block.read(p,1,imageblock_data_rate::sample).v.x,block.read(p,2,imageblock_data_rate::sample).v.x,block.read(p,3,imageblock_data_rate::sample).v.x);
 block.write(c,p,0xf);
}
fragment half4 finish(half4 v [[color(0)]]) {return v+half4(4,8,12,16);}
)msl" options:nil error:&err];
        CHECK(lib);
        constexpr int W = 67, H = 35;
        const auto fmt = MTLPixelFormatRGBA16Float;
        auto t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                    width:W
                                                                   height:H
                                                                mipmapped:NO];
        t.usage = MTLTextureUsageRenderTarget;
        t.storageMode = MTLStorageModeShared;
        auto dst = [d newTextureWithDescriptor:t];
        CHECK(dst);
        t.textureType = MTLTextureType2DMultisample;
        t.sampleCount = 4;
        t.storageMode = MTLStorageModeMemoryless;
        auto ms = [d newTextureWithDescriptor:t];
        CHECK(ms);
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"fullscreen"];
        pd.rasterSampleCount = 4;
        pd.colorAttachments[0].pixelFormat = fmt;
        pd.fragmentFunction = [lib newFunctionWithName:@"paint"];
        auto paint = [d newRenderPipelineStateWithDescriptor:pd error:&err];
        CHECK(paint);
        pd.fragmentFunction = [lib newFunctionWithName:@"finish"];
        auto finish = [d newRenderPipelineStateWithDescriptor:pd error:&err];
        CHECK(finish);
        auto tile = [MTLTileRenderPipelineDescriptor new];
        tile.tileFunction = [lib newFunctionWithName:@"combine"];
        tile.rasterSampleCount = 4;
        tile.colorAttachments[0].pixelFormat = fmt;
        tile.threadgroupSizeMatchesTileSize = YES;
        auto combine = [d newRenderPipelineStateWithTileDescriptor:tile
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&err];
        CHECK(combine);
        auto desc = [MTLRenderPassDescriptor renderPassDescriptor];
        desc.tileWidth = 32;
        desc.tileHeight = 16;
        auto att = desc.colorAttachments[0];
        att.texture = ms;
        att.resolveTexture = dst;
        att.loadAction = MTLLoadActionClear;
        att.storeAction = MTLStoreActionMultisampleResolve;
        auto q = [d newCommandQueue];
        auto cb = [q commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:desc];
        CHECK(enc);
        printf("device=%s pixelSize=%dx%d tile=%lux%lu samples=%lu\n", d.name.UTF8String, W, H,
               enc.tileWidth, enc.tileHeight, ms.sampleCount);
        [enc setRenderPipelineState:paint];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc setRenderPipelineState:combine];
        [enc dispatchThreadsPerTile:MTLSizeMake(32, 16, 1)];
        [enc setRenderPipelineState:finish];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        err = cb.error;
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        _Float16 data[H * W][4];
        [dst getBytes:data bytesPerRow:W * 8 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        int bad = 0;
        for (auto &p : data)
            if (p[0] != 5 || p[1] != 10 || p[2] != 15 || p[3] != 20)
                ++bad;
        printf("first=(%g,%g,%g,%g) last=(%g,%g,%g,%g) correct=%d/%d\n", (double)data[0][0],
               (double)data[0][1], (double)data[0][2], (double)data[0][3], (double)data[W * H - 1][0],
               (double)data[W * H - 1][1], (double)data[W * H - 1][2], (double)data[W * H - 1][3],
               W * H - bad, W * H);
        return bad != 0;
    }
}
