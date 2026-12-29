// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#import <Metal/Metal.h>
#include <native_metal/resource_contract.h>

// Only for device-owned allocations. Never call for heaps, buffer aliases, IOSurfaces
// or imported storage. Both CPU transfers must be able to use the synchronous Shared
// blitter. Restrict the experiment to large power-of-two RGBA8 lookup textures:
// at 128 KiB the fixed 4 KiB metadata page is at most 1/32 of the image. A small
// upper bound also leaves room for the full-image staging buffer on CPU uploads.
static inline bool nm_a829_sample_ubwc(uint32_t chip, MTLTextureDescriptor *d) {
    if (chip != NM_ADRENO829_CHIP_ID || d.storageMode != MTLStorageModeShared ||
        d.textureType != MTLTextureType2D || d.pixelFormat != MTLPixelFormatRGBA8Unorm ||
        d.usage != MTLTextureUsageShaderRead || d.sampleCount != 1 || d.mipmapLevelCount != 1 ||
        d.depth != 1 || d.arrayLength != 1 || !d.allowGPUOptimizedContents ||
        d.compressionType != MTLTextureCompressionTypeLossless ||
        d.hazardTrackingMode == MTLHazardTrackingModeUntracked) return false;
    const NSUInteger w = d.width, h = d.height;
    return w >= 64 && h >= 64 && w <= 4096 && h <= 4096 &&
           (w & (w - 1)) == 0 && (h & (h - 1)) == 0 && w * h >= 32768;
}
