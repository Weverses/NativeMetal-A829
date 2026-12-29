#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <vector>
static NSString *ms = @R"S(
#include <metal_stdlib>
using namespace metal;
kernel void mixed(device const float4 *src [[buffer(0)]],device const uint *lut [[buffer(1)]],
  constant uint& count [[buffer(2)]],device const uint *active [[buffer(3)]],device const float4 *scale [[buffer(4)]],
  texture2d<float> sky [[texture(0)]],device float4 *out [[buffer(5)]],uint i [[thread_position_in_grid]]){
 if(i>=count||!active[i])return;
 constexpr sampler s(coord::normalized,filter::linear,address::repeat);
 float2 uv=(float2(lut[i]%64,(lut[i]/64)%32)+0.5f)/float2(64,32);
 out[lut[i]]+=src[i]*scale[i]*sky.sample(s,uv,level(0));
}
)S";
int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:ms options:nil error:&err];
        MTLComputePipelineReflection *refl = nil;
        auto fn = [lib newFunctionWithName:@"mixed"];
        auto ps = fn ? [dev newComputePipelineStateWithFunction:fn
                                                        options:MTLPipelineOptionBindingInfo |
                                                                MTLPipelineOptionBufferTypeInfo
                                                     reflection:&refl
                                                          error:&err]
                     : nil;
        if (!ps) {
            NSLog(@"%@", err);
            return 2;
        }
        for (id<MTLBinding> b in refl.bindings)
            printf("%s:%ld[%lu],%ld ", b.name.UTF8String, (long)b.type, b.index, (long)b.access);
        printf("\n");
        const unsigned n = 65536;
        auto a = [dev newBufferWithLength:n * 16 options:MTLResourceStorageModeShared];
        auto b = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        auto c = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        auto d = [dev newBufferWithLength:n * 16 options:MTLResourceStorageModeShared];
        auto o = [dev newBufferWithLength:n * 16 options:MTLResourceStorageModeShared];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:64
                                                                    height:32
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead;
        auto tex = [dev newTextureWithDescriptor:td];
        if (!tex || !a || !b || !c || !d || !o || !q)
            return 3;
        std::vector<uint32_t> pixels(2048);
        for (unsigned i = 0; i < n; i++) {
            for (int j = 0; j < 4; j++) {
                ((float *)a.contents)[i * 4 + j] = 1;
                ((float *)d.contents)[i * 4 + j] = 2;
                ((float *)o.contents)[i * 4 + j] = 4;
            }
            ((unsigned *)b.contents)[i] = i;
            ((unsigned *)c.contents)[i] = i % 3;
            if (i < 2048)
                pixels[i] = i % 2 ? 0xff00ffffu : 0xffff0000u;
        }
        [tex replaceRegion:MTLRegionMake2D(0, 0, 64, 32) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:256];
        auto cmd = [q commandBuffer];
        auto e = [cmd computeCommandEncoder];
        [e setComputePipelineState:ps];
        [e setBuffer:a offset:0 atIndex:0];
        [e setBuffer:b offset:0 atIndex:1];
        [e setBytes:&n length:4 atIndex:2];
        [e setBuffer:c offset:0 atIndex:3];
        [e setBuffer:d offset:0 atIndex:4];
        [e setTexture:tex atIndex:0];
        [e setBuffer:o offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(n / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return 4;
        unsigned bad = 0;
        for (unsigned i = 0; i < n; i++)
            for (int j = 0; j < 4; j++) {
                float want = 4 + ((i % 3 && (pixels[i % 2048] >> (8 * j) & 255)) ? 2 : 0),
                      got = ((float *)o.contents)[i * 4 + j];
                if (got != want && ++bad == 1)
                    printf("first %u/%d got %.4g want %.4g\n", i, j, got, want);
            }
        printf("bad=%u/%u\n", bad, n * 4);
        return !!bad;
    }
}
