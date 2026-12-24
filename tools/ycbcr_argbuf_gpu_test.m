// Real-GPU Metal verification for Wave E-3 YCbCr Argument Buffer lifetime & isolation.
//
// Build on macOS (or cross-compile for Y900 arm64e):
//   clang -fobjc-arc -O2 -framework Foundation -framework Metal -framework IOSurface \
//     tools/ycbcr_argbuf_gpu_test.m -o ycbcr_argbuf_gpu_test
//
// What this tests on real Adreno 830 / NativeMetal V2 hardware:
//   1. Consecutive NV12 IOSurface updates (6 frames) sampled via an MTLArgumentEncoder
//      argument buffer + `useResource:usage:MTLResourceUsageRead` produce accurate,
//      monotonically increasing RGBA8 luma readbacks on every frame.
//   2. A delayed CommandBuffer that encodes Frame A (`Y=50`) into its own argument buffer
//      and pins the outer YCbCr texture via `useResource:` BEFORE 6 newer refreshes
//      (exceeding the 4-entry `_retiredArgSlots` ring) still reads intact Frame A pixels
//      when committed and executed later — zero dangling `gpuResourceID`, zero overwrite,
//      zero GPU fault.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static IOSurfaceRef create_nv12_surface(size_t w, size_t h) {
    const size_t yBpr = (w + 63u) & ~63u;
    const size_t uvW = w / 2u;
    const size_t uvH = h / 2u;
    const size_t uvBpr = (uvW * 2u + 63u) & ~63u;
    const size_t ySize = yBpr * h;
    const size_t uvSize = uvBpr * uvH;
    NSDictionary *plane0 = @{
        (id)kIOSurfacePlaneWidth: @(w),
        (id)kIOSurfacePlaneHeight: @(h),
        (id)kIOSurfacePlaneBytesPerRow: @(yBpr),
        (id)kIOSurfacePlaneBytesPerElement: @(1),
        (id)kIOSurfacePlaneOffset: @(0),
        (id)kIOSurfacePlaneSize: @(ySize),
    };
    NSDictionary *plane1 = @{
        (id)kIOSurfacePlaneWidth: @(uvW),
        (id)kIOSurfacePlaneHeight: @(uvH),
        (id)kIOSurfacePlaneBytesPerRow: @(uvBpr),
        (id)kIOSurfacePlaneBytesPerElement: @(2),
        (id)kIOSurfacePlaneOffset: @(ySize),
        (id)kIOSurfacePlaneSize: @(uvSize),
    };
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(w),
        (id)kIOSurfaceHeight: @(h),
        (id)kIOSurfacePixelFormat: @(0x34323076u), // '420v' (420YpCbCr8BiPlanarVideoRange)
        (id)kIOSurfaceAllocSize: @(ySize + uvSize),
        (id)kIOSurfacePlaneInfo: @[plane0, plane1],
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

static void fill_nv12_surface(IOSurfaceRef surf, uint8_t yVal, uint8_t uvVal) {
    IOSurfaceLock(surf, 0, NULL);
    uint8_t *yBase = (uint8_t *)IOSurfaceGetBaseAddressOfPlane(surf, 0);
    size_t yBpr = IOSurfaceGetBytesPerRowOfPlane(surf, 0);
    size_t yH = IOSurfaceGetHeightOfPlane(surf, 0);
    memset(yBase, yVal, yBpr * yH);
    uint8_t *uvBase = (uint8_t *)IOSurfaceGetBaseAddressOfPlane(surf, 1);
    size_t uvBpr = IOSurfaceGetBytesPerRowOfPlane(surf, 1);
    size_t uvH = IOSurfaceGetHeightOfPlane(surf, 1);
    memset(uvBase, uvVal, uvBpr * uvH);
    IOSurfaceUnlock(surf, 0, NULL);
}

// Limited-range (video range) Y [16..235] with neutral UV=128 maps linearly to RGB ~= (Y - 16) / 219 * 255.
static int expected_luma_u8(uint8_t yVal) {
    double norm = ((double)yVal - 16.0) / 219.0;
    if (norm < 0.0) norm = 0.0;
    if (norm > 1.0) norm = 1.0;
    return (int)lround(norm * 255.0);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "FAIL: no Metal device\n");
            return 1;
        }
        printf("Device: %s\n", dev.name.UTF8String);

        NSString *msl =
            @"#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "struct Args { texture2d<float> tex [[id(0)]]; };\n"
             "kernel void sample_argbuf(constant Args &args [[buffer(0)]],\n"
             "                          device uchar4 *outPx [[buffer(1)]],\n"
             "                          uint gid [[thread_position_in_grid]]) {\n"
             "    if (gid != 0) return;\n"
             "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
             "    float4 c = args.tex.sample(s, float2(0.5, 0.5));\n"
             "    uchar4 q = uchar4(clamp(c * 255.0 + 0.5, 0.0, 255.0));\n"
             "    outPx[0] = q;\n"
             "}\n";

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "FAIL: shader compile error: %s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"sample_argbuf"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "FAIL: compute PSO error: %s\n", err.localizedDescription.UTF8String);
            return 3;
        }

        id<MTLArgumentEncoder> argEnc = [fn newArgumentEncoderWithBufferIndex:0];
        if (!argEnc) {
            fprintf(stderr, "FAIL: newArgumentEncoderWithBufferIndex returned nil\n");
            return 4;
        }

        id<MTLCommandQueue> q1 = [dev newCommandQueue];
        id<MTLCommandQueue> q2 = [dev newCommandQueue];
        IOSurfaceRef surf = create_nv12_surface(64, 64);
        if (!surf) {
            fprintf(stderr, "FAIL: IOSurfaceCreate failed\n");
            return 5;
        }
        fill_nv12_surface(surf, 40, 128);

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)500
                                                                                      width:64
                                                                                     height:64
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> ycbcrTex = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        if (!ycbcrTex) {
            fprintf(stderr, "FAIL: newTextureWithDescriptor(fmt=500, iosurface) returned nil\n");
            CFRelease(surf);
            return 6;
        }

        // Phase 1: 6 consecutive refreshes sampled immediately via Argument Buffer.
        const uint8_t seqY[6] = {40, 80, 120, 160, 200, 230};
        id<MTLBuffer> argBuf = [dev newBufferWithLength:argEnc.encodedLength options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBuf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        int prevR = -1;
        for (int i = 0; i < 6; ++i) {
            fill_nv12_surface(surf, seqY[i], 128);
            [argEnc setArgumentBuffer:argBuf offset:0];
            [argEnc setTexture:ycbcrTex atIndex:0];

            memset(outBuf.contents, 0, 16);
            id<MTLCommandBuffer> cb = [q1 commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:pso];
            [ce setBuffer:argBuf offset:0 atIndex:0];
            [ce setBuffer:outBuf offset:0 atIndex:1];
            [ce useResource:ycbcrTex usage:MTLResourceUsageRead];
            [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
                fprintf(stderr, "FAIL: Phase 1 frame %d status=%lu err=%s\n",
                        i, (unsigned long)cb.status, cb.error.localizedDescription.UTF8String);
                CFRelease(surf);
                return 7;
            }
            const uint8_t *px = (const uint8_t *)outBuf.contents;
            const int exp = expected_luma_u8(seqY[i]);
            printf("Phase 1 frame %d (Y=%u, exp~%d): RGBA=(%u,%u,%u,%u)\n",
                   i, seqY[i], exp, px[0], px[1], px[2], px[3]);
            if (abs((int)px[0] - exp) > 20 || abs((int)px[1] - exp) > 20 ||
                abs((int)px[2] - exp) > 20 || px[3] < 250 || (int)px[0] <= prevR) {
                fprintf(stderr, "FAIL: Phase 1 pixel mismatch on frame %d\n", i);
                CFRelease(surf);
                return 8;
            }
            prevR = (int)px[0];
        }

        // Phase 2: Encode Frame A (`Y=45`, dark) into argBufDelayed + pin via `useResource:` on
        // uncommitted `cbDelayed`, then push 6 newer bright refreshes (overflowing the 4-entry
        // `_retiredArgSlots` ring), execute latest (`Y=232`, bright), THEN commit `cbDelayed`
        // and verify `cbDelayed` STILL samples intact dark Frame A pixels!
        id<MTLBuffer> argBufDelayed = [dev newBufferWithLength:argEnc.encodedLength options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBufDelayed = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        memset(outBufDelayed.contents, 0, 16);

        fill_nv12_surface(surf, 45, 128);
        [argEnc setArgumentBuffer:argBufDelayed offset:0];
        [argEnc setTexture:ycbcrTex atIndex:0];

        id<MTLCommandBuffer> cbDelayed = [q2 commandBuffer];
        id<MTLComputeCommandEncoder> ceDelayed = [cbDelayed computeCommandEncoder];
        [ceDelayed setComputePipelineState:pso];
        [ceDelayed setBuffer:argBufDelayed offset:0 atIndex:0];
        [ceDelayed setBuffer:outBufDelayed offset:0 atIndex:1];
        [ceDelayed useResource:ycbcrTex usage:MTLResourceUsageRead];
        [ceDelayed dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ceDelayed endEncoding];

        const uint8_t newerY[6] = {110, 140, 170, 195, 215, 232};
        for (int i = 0; i < 6; ++i) {
            fill_nv12_surface(surf, newerY[i], 128);
            [argEnc setArgumentBuffer:argBuf offset:0];
            [argEnc setTexture:ycbcrTex atIndex:0];
        }
        // Execute latest frame (`Y=232`) first.
        memset(outBuf.contents, 0, 16);
        id<MTLCommandBuffer> cbLatest = [q1 commandBuffer];
        id<MTLComputeCommandEncoder> ceLatest = [cbLatest computeCommandEncoder];
        [ceLatest setComputePipelineState:pso];
        [ceLatest setBuffer:argBuf offset:0 atIndex:0];
        [ceLatest setBuffer:outBuf offset:0 atIndex:1];
        [ceLatest useResource:ycbcrTex usage:MTLResourceUsageRead];
        [ceLatest dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ceLatest endEncoding];
        [cbLatest commit];
        [cbLatest waitUntilCompleted];
        const uint8_t *pxLatest = (const uint8_t *)outBuf.contents;
        const int expLatest = expected_luma_u8(232);
        printf("Phase 2 latest (Y=232, exp~%d): RGBA=(%u,%u,%u,%u)\n",
               expLatest, pxLatest[0], pxLatest[1], pxLatest[2], pxLatest[3]);
        if (cbLatest.status != MTLCommandBufferStatusCompleted || cbLatest.error != nil ||
            abs((int)pxLatest[0] - expLatest) > 20) {
            fprintf(stderr, "FAIL: Phase 2 latest frame mismatch\n");
            CFRelease(surf);
            return 9;
        }

        // Now commit the delayed CB whose Argument Buffer referenced Frame A (`Y=45`) BEFORE 6 refreshes!
        [cbDelayed commit];
        [cbDelayed waitUntilCompleted];
        const uint8_t *pxDelayed = (const uint8_t *)outBufDelayed.contents;
        const int expDelayed = expected_luma_u8(45);
        printf("Phase 2 delayed (Y=45, exp~%d): RGBA=(%u,%u,%u,%u)\n",
               expDelayed, pxDelayed[0], pxDelayed[1], pxDelayed[2], pxDelayed[3]);
        if (cbDelayed.status != MTLCommandBufferStatusCompleted || cbDelayed.error != nil ||
            abs((int)pxDelayed[0] - expDelayed) > 20 || abs((int)pxDelayed[1] - expDelayed) > 20 ||
            abs((int)pxDelayed[2] - expDelayed) > 20 || pxDelayed[3] < 250) {
            fprintf(stderr, "FAIL: Phase 2 delayed ArgumentBuffer backing was overwritten or invalid!\n");
            CFRelease(surf);
            return 10;
        }

        CFRelease(surf);
        printf("PASS: ycbcr_argbuf_gpu_test (6 consecutive frames + delayed >4-refresh ArgBuf pin)\n");
        return 0;
    }
}
