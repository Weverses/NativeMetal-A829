// SPDX-License-Identifier: MIT
// Compare plain and runtime-compiled CIKL on the selected Metal device.
#import <CoreImage/CoreImage.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

enum { Side = 128, Count = Side * Side };

static BOOL check(CIContext *ctx, CIImage *image, CGColorSpaceRef space, const char *label,
                  const uint8_t expected[4]) {
    if (!image) {
        fprintf(stderr, "%s: no output image\n", label);
        return NO;
    }
    uint8_t pixels[Count][4] = {};
    [ctx render:image
          toBitmap:pixels
          rowBytes:4 * Side
            bounds:CGRectMake(0, 0, Side, Side)
            format:kCIFormatRGBA8
        colorSpace:space];
    unsigned matches = 0;
    for (unsigned i = 0; i < Count; ++i)
        matches += !memcmp(pixels[i], expected, 4);
    printf("%s: %u/%u first=(%u,%u,%u,%u)\n", label, matches, Count, pixels[0][0], pixels[0][1], pixels[0][2],
           pixels[0][3]);
    return matches == Count;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev)
            return 2;
        printf("device: %s\n", dev.name.UTF8String);
        CIContext *ctx = [CIContext contextWithMTLDevice:dev
                                                 options:@{
                                                     kCIContextWorkingColorSpace : NSNull.null,
                                                     kCIContextCacheIntermediates : @NO
                                                 }];
        if (!ctx)
            return 2;
        CGRect bounds = CGRectMake(0, 0, Side, Side);
        CIImage *red = [[CIImage imageWithColor:[CIColor colorWithRed:1 green:0
                                                                 blue:0]] imageByCroppingToRect:bounds];
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        BOOL plain = check(ctx, red, space, "plain", (const uint8_t[]){255, 0, 0, 255});
        // Use the legacy source API deliberately: a precompiled filter skips the runtime header.
        CIColorKernel *kernel = [CIColorKernel
            kernelWithString:
                @"kernel vec4 opd_rgb_check(__sample color) { return vec4(1.0 - color.rgb, color.a); }"];
        CIImage *inverted = [kernel applyWithExtent:bounds arguments:@[ red ]];
        BOOL filtered = check(ctx, inverted, space, "CIKL", (const uint8_t[]){0, 255, 255, 255});
        CGColorSpaceRelease(space);
        return plain && filtered ? 0 : 1;
    }
}
