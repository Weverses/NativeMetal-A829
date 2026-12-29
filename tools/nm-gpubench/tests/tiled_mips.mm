// SPDX-License-Identifier: BSD-2-Clause-Patent
// CPU writes are checked by shader reads; CPU reads are checked against
// independent GPU uploads. A CPU round-trip alone could hide a bad swizzle.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void inspect(texture2d<float,access::read> image [[texture(0)]],
                    device uint *out [[buffer(0)]],
                    constant uint3 &size [[buffer(1)]],
                    uint2 p [[thread_position_in_grid]]) {
    if (p.x >= size.x || p.y >= size.y) return;
    uint4 v = uint4(image.read(p, size.z) * 255.f + 0.5f);
    out[p.y * size.x + p.x] = v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
}
)";

static bool complete(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return true;
    NSLog(@"command failed: %@", cb.error);
    return false;
}

static bool equal(const char *path, unsigned level, const uint32_t *ref, const uint32_t *got, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (ref[i] == got[i]) continue;
        fprintf(stderr, "FAIL %s mip=%u index=%zu expected=%08x actual=%08x\n", path, level, i, ref[i], got[i]);
        return false;
    }
    return true;
}

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inspect"] error:&err];
        if (!q || !pso) { NSLog(@"setup failed: %@", err); return 1; }
        // Exercise both DDR bank bits, non-integral tile heights, and the 1x1 tail.
        constexpr unsigned W = 2048, H = 273, count = 12;
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:W height:H mipmapped:YES];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead;
        auto tex = [dev newTextureWithDescriptor:d];
        auto buffer = [dev newBufferWithLength:(W * H + 1) * 4 options:MTLResourceStorageModeShared];
        if (!tex || !buffer || tex.mipmapLevelCount != count) return 2;
        std::vector<std::vector<uint32_t>> input(count);
        unsigned total = 0;
        // Populate all mips before checking any so overlapping levels cannot pass.
        for (unsigned m = 0; m < count; ++m) {
            const unsigned w = W >> m, h = std::max(1u, H >> m);
            total += w * h;
            input[m].resize(w * h + 1);
            for (unsigned i = 0; i < w * h; ++i) input[m][i] = (i * 1234567u) ^ (m * 7182937u + 1);
            input[m].back() = 0xa5a5a5a5;
            [tex replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:m withBytes:input[m].data() bytesPerRow:w * 4];
        }
        for (unsigned m = 0; m < count; ++m) @autoreleasepool {
            const unsigned w = W >> m, h = std::max(1u, H >> m);
            const unsigned args[4] = {w, h, m, 0};
            std::memset(buffer.contents, 0xa5, buffer.length);
            auto cb = [q commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setTexture:tex atIndex:0];
            [e setBuffer:buffer offset:0 atIndex:0];
            [e setBytes:args length:sizeof(args) atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake((w+15)/16,(h+15)/16,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
            [e endEncoding];
            if (!complete(cb) || !equal("shader", m, input[m].data(), (const uint32_t *)buffer.contents, w*h + 1))
                return 3;

            const unsigned stride = (w + 63) & ~63u;
            auto src = (uint32_t *)buffer.contents;
            std::vector<uint32_t> ref((w + 3) * h, 0xa5a5a5a5), read = ref;
            for (unsigned j = 0; j < h; ++j)
                for (unsigned i = 0; i < w; ++i)
                    ref[j * (w + 3) + i] = src[j * stride + i] = ~input[m][j * w + i];
            auto upload = [q commandBuffer];
            auto b = [upload blitCommandEncoder];
            [b copyFromBuffer:buffer sourceOffset:0 sourceBytesPerRow:stride * 4 sourceBytesPerImage:stride * h * 4
                    sourceSize:MTLSizeMake(w,h,1) toTexture:tex destinationSlice:0 destinationLevel:m
             destinationOrigin:MTLOriginMake(0,0,0)];
            [b endEncoding];
            if (!complete(upload)) return 4;
            [tex getBytes:read.data() bytesPerRow:(w + 3) * 4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:m];
            if (!equal("readback", m, ref.data(), read.data(), read.size())) return 5;
        }
        printf("PASS levels=%u texels=%u shader+blit\n", count, total);
    }
}
