// SPDX-License-Identifier: BSD-2-Clause-Patent
// From repository root: xcrun --sdk macosx clang++ -std=c++20 -fobjc-arc -Ischema/include \
//   objc/NativeAdrenoMetalV2/tests/nm_sample_ubwc_test.mm -framework Foundation -framework Metal -o /tmp/nm_sample_test
#import "../nm_sample_ubwc.h"
#include <cstdio>

int main() {
    @autoreleasepool {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                  width:256 height:128 mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead;
        auto eligible = [](MTLTextureDescriptor *t) { return nm_a829_sample_ubwc(NM_ADRENO829_CHIP_ID, t); };
        if (!eligible(d) || nm_a829_sample_ubwc(NM_ADRENO840_CHIP_ID, d) ||
            nm_a829_sample_ubwc(NM_ADRENO750_CHIP_ID, d)) return 1;
        d.width = d.height = 4096;
        if (!eligible(d)) return 2;
        d.width = d.height = 512;
#define REJECT(change) do { MTLTextureDescriptor *t = [d copy]; t.change; if (eligible(t)) { \
    std::fprintf(stderr, "unexpected compression for %s\n", #change); return 3; } } while (0)
        REJECT(usage = MTLTextureUsageUnknown);
        REJECT(usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        REJECT(usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget);
        REJECT(usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView);
        REJECT(allowGPUOptimizedContents = NO);
        REJECT(hazardTrackingMode = MTLHazardTrackingModeUntracked);
        REJECT(storageMode = MTLStorageModePrivate);
        REJECT(pixelFormat = MTLPixelFormatDepth32Float);
        REJECT(pixelFormat = MTLPixelFormatBGRA8Unorm);
        REJECT(pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB);
        REJECT(pixelFormat = MTLPixelFormatR8Unorm);
        REJECT(mipmapLevelCount = 2);
        REJECT(sampleCount = 2);
        REJECT(textureType = MTLTextureType2DArray);
        REJECT(arrayLength = 2);
        REJECT(depth = 2);
        REJECT(width = 511);
        REJECT(height = 32);
        REJECT(width = 8192);
        d.width = 128;
        REJECT(height = 128);
#undef REJECT
        std::puts("PASS A829 Shared RGBA8 sampling bounds and exclusions");
    }
}
