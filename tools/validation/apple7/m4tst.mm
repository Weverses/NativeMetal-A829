#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
#define CHECK(x)                                                                                           \
    if (!(x)) {                                                                                            \
        NSLog(@"failed %s: %@", #x, err);                                                                  \
        return 2;                                                                                          \
    }
        CHECK(d);
        auto compiler = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        CHECK(compiler);
        auto ld = [MTL4LibraryDescriptor new];
        ld.source = @R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void doubler(device const uint *a [[buffer(0)]], device uint *b [[buffer(1)]], texture2d<uint,access::read> t [[texture(0)]]) {
 *b=2u*(*a)+t.read(uint2(0)).x;
}
)msl";
        auto lib = [compiler newLibraryWithDescriptor:ld error:&err];
        CHECK(lib);
        auto f = [MTL4LibraryFunctionDescriptor new];
        f.library = lib;
        f.name = @"doubler";
        auto pd = [MTL4ComputePipelineDescriptor new];
        pd.computeFunctionDescriptor = f;
        auto ps = [compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];
        CHECK(ps);
        auto args = [MTL4ArgumentTableDescriptor new];
        args.maxBufferBindCount = 2;
        args.maxTextureBindCount = 1;
        auto table = [d newArgumentTableWithDescriptor:args error:&err];
        CHECK(table);
        auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        CHECK(rs);
        auto t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                    width:1
                                                                   height:1
                                                                mipmapped:NO];
        t.usage = MTLTextureUsageShaderRead;
        t.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex[2];
        uint32_t u[] = {7, 11};
        for (int i = 0; i < 2; i++) {
            tex[i] = [d newTextureWithDescriptor:t];
            CHECK(tex[i]);
            [tex[i] replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&u[i] bytesPerRow:4];
            [rs addAllocation:tex[i]];
        }
        auto b = [d newBufferWithLength:5 * 256 options:MTLResourceStorageModeShared];
        CHECK(b);
        [rs addAllocation:b];
        [rs commit];
        auto q = [d newMTL4CommandQueue];
        auto a = [d newCommandAllocator];
        auto cb = [d newCommandBuffer];
        auto ev = [d newSharedEvent];
        CHECK(q && a && cb && ev);
        printf("device=%s\n", d.name.UTF8String);
        for (int pass = 0; pass < 2; pass++) {
            uint32_t *v = (uint32_t *)b.contents;
            v[0] = 3 + pass;
            v[64] = 4 + pass;
            v[128] = v[192] = v[256] = 0;
            [cb beginCommandBufferWithAllocator:a];
            [cb useResidencySet:rs];
            auto e = [cb computeCommandEncoder];
            CHECK(e);
            [e setComputePipelineState:ps];
            [e setArgumentTable:table];
            for (int i = 0; i < 3; i++) {
                [table setAddress:b.gpuAddress + i * 256 atIndex:0];
                [table setAddress:b.gpuAddress + (i + 2) * 256 atIndex:1];
                [table setTexture:tex[i ? 1 : 0].gpuResourceID atIndex:0];
                if (i == 2)
                    [e barrierAfterEncoderStages:MTLStageDispatch
                             beforeEncoderStages:MTLStageDispatch
                               visibilityOptions:MTL4VisibilityOptionDevice];
                [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            [e endEncoding];
            [cb endCommandBuffer];
            [q commit:&cb count:1];
            [q signalEvent:ev value:pass + 1];
            CHECK([ev waitUntilSignaledValue:pass + 1 timeoutMS:3000]);
            printf("pass %d: %u,%u -> %u,%u,%u\n", pass, v[0], v[64], v[128], v[192], v[256]);
            CHECK(v[128] == 13 + pass * 2 && v[192] == 19 + pass * 2 && v[256] == 37 + pass * 4);
            [a reset];
        }
        return 0;
    }
}
