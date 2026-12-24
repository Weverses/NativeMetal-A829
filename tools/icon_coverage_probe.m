// Draw an offscreen shape directly and through the stencil test. No window or app data.
// xcrun clang -arch arm64e -mmacosx-version-min=15.0 -fobjc-arc -O2 -Wall -Wextra -Werror \
//   -framework Foundation -framework Metal tools/icon_coverage_probe.m -o icon_coverage_probe
// Run once per case and per environment, e.g. icon_coverage_probe 4 d24s8 --pixels
// NATIVE_METAL_SINGLE_SAMPLE=0 icon_coverage_probe 4 direct
// Exit 0 = valid image, 1 = invalid pixels, 2 = setup/encoding error, 3 = GPU error,
// 64 = usage, 77 = unsupported. Inspect 'partial' separately for real MSAA coverage.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { W = 64, H = 64, ROW = 4 * W };
typedef struct { float x, y; } ProbeVertex;
static const ProbeVertex shape[] = {{6.125f, 8.375f}, {57.375f, 21.125f}, {15.625f, 55.875f}};
static const ProbeVertex screen[] = {{0, 0}, {2 * W, 0}, {0, 2 * H}};
static NSString *const msl = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "vertex float4 vs(uint i [[vertex_id]], constant float2 *p [[buffer(0)]]) {\n"
    "  return float4(p[i] * float2(1.0/32, -1.0/32) + float2(-1, 1), 0.5, 1);\n"
    "}\n"
    "fragment float4 fs() { return float4(1.0); }\n";

typedef struct {
    MTLPixelFormat stencil;
    BOOL depth, split, fragmentless, keepColor, pixels;
    NSUInteger samples;
} Case;

static id<MTLTexture> target(id<MTLDevice> dev, MTLPixelFormat format, NSUInteger samples) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                              width:W height:H mipmapped:NO];
    t.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    t.sampleCount = samples;
    t.usage = MTLTextureUsageRenderTarget;
    t.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:t];
}

static id<MTLRenderPipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, Case c, BOOL mask) {
    MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = [lib newFunctionWithName:@"vs"];
    if (!(mask && c.fragmentless)) p.fragmentFunction = [lib newFunctionWithName:@"fs"];
    if (!p.vertexFunction || (!(mask && c.fragmentless) && !p.fragmentFunction)) return nil;
    p.rasterSampleCount = c.samples;
    p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    p.colorAttachments[0].writeMask = mask ? MTLColorWriteMaskNone : MTLColorWriteMaskAll;
    p.stencilAttachmentPixelFormat = c.stencil;
    if (c.depth) p.depthAttachmentPixelFormat = c.stencil;
    NSError *err = nil;
    id<MTLRenderPipelineState> state = [dev newRenderPipelineStateWithDescriptor:p error:&err];
    if (!state) fprintf(stderr, "error=pipeline mask=%d code=%ld %s\n", mask, (long)err.code,
                        err.localizedDescription.UTF8String ?: "");
    return state;
}

static id<MTLDepthStencilState> stencilState(id<MTLDevice> dev, BOOL write) {
    MTLStencilDescriptor *s = [MTLStencilDescriptor new];
    s.stencilCompareFunction = write ? MTLCompareFunctionAlways : MTLCompareFunctionEqual;
    s.depthStencilPassOperation = write ? MTLStencilOperationReplace : MTLStencilOperationKeep;
    s.readMask = 0xff;
    s.writeMask = write ? 0xff : 0;
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = MTLCompareFunctionAlways;
    d.depthWriteEnabled = NO;
    d.frontFaceStencil = s;
    d.backFaceStencil = s;
    return [dev newDepthStencilStateWithDescriptor:d];
}

static void draw(id<MTLRenderCommandEncoder> encoder, id<MTLRenderPipelineState> state,
                 id<MTLDepthStencilState> stencil, const ProbeVertex *positions) {
    [encoder setRenderPipelineState:state];
    if (stencil) {
        [encoder setDepthStencilState:stencil];
        [encoder setStencilReferenceValue:7];
    }
    [encoder setVertexBytes:positions length:sizeof(shape) atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

// For each directed edge, evaluate the cross product over the entire unit pixel.
// Only classify pixels whose four corners are strictly inside or outside one edge.
// An implementation may choose any sample pattern for the remaining edge pixels.
static int expected(int x, int y) {
    BOOL inside = YES;
    for (int i = 0; i < 3; ++i) {
        const ProbeVertex a = shape[i], b = shape[(i+1)%3];
        float dx = b.x - a.x, dy = b.y - a.y;
        float cross = dx * (y + 0.5f - a.y) - dy * (x + 0.5f - a.x);
        float extent = 0.5f * (fabsf(dx) + fabsf(dy));
        if (cross < -extent) return 0;
        if (cross <= extent) inside = NO;
    }
    return inside ? 255 : -1;
}

static int inspect(id<MTLBuffer> buffer, Case c) {
    const uint8_t *bytes = buffer.contents;
    uint8_t gray[W*H];
    int hist[256] = {0}, bad = 0, outside = 0, inside = 0, sum = 0;
    for (int i = 0; i < W*H; ++i) {
        const uint8_t *p = bytes + 4 * i;
        int ref = expected(i%W, i/W);
        if (p[0] != p[1] || p[0] != p[2] || p[3] != 255) ++bad;
        if (ref == 0 && p[0]) ++outside;
        if (ref == 255 && p[0] != 255) ++inside;
        gray[i] = p[0];
        ++hist[p[0]];
        sum += p[0];
    }
    int partial = W*H - hist[0] - hist[255];
    printf("black=%d white=%d partial=%d area=%.3f missing=%d excess=%d bad_rgba=%d levels=",
           hist[0], hist[255], partial, sum/255.0, inside, outside, bad);
    for (int i = 0; i <= 255; ++i) if (hist[i]) printf("%d:%d,", i, hist[i]);
    putchar('\n');
    if (c.pixels) {
        NSData *data = [NSData dataWithBytes:gray length:sizeof(gray)];
        printf("gray64=%s\n", [data base64EncodedStringWithOptions:0].UTF8String);
    }
    return (bad || inside || outside || (c.samples == 1 && partial)) ? 1 : 0;
}

static int run(Case c, const char *label) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "error=no_device\n"); return 2; }
    printf("device=%s requested=%lu case=%s split=%d fragmentless=%d store_resolve=%d "
           "support2=%d support4=%d support8=%d support24=%d\n",
           dev.name.UTF8String, (unsigned long)c.samples, label, c.split, c.fragmentless, c.keepColor,
           [dev supportsTextureSampleCount:2], [dev supportsTextureSampleCount:4],
           [dev supportsTextureSampleCount:8], dev.isDepth24Stencil8PixelFormatSupported);
    if (![dev supportsTextureSampleCount:c.samples] ||
        (c.stencil == MTLPixelFormatDepth24Unorm_Stencil8 && !dev.isDepth24Stencil8PixelFormatSupported))
        return 77;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:nil error:&err];
    if (!lib) { fprintf(stderr, "error=library %s\n", err.localizedDescription.UTF8String ?: ""); return 2; }
    id<MTLRenderPipelineState> paint = pipeline(dev, lib, c, NO);
    id<MTLRenderPipelineState> mask = c.stencil ? pipeline(dev, lib, c, YES) : nil;
    id<MTLDepthStencilState> write = c.stencil ? stencilState(dev, YES) : nil;
    id<MTLDepthStencilState> test = c.stencil ? stencilState(dev, NO) : nil;
    if (!paint || (c.stencil && (!mask || !write || !test))) return 2;
    id<MTLTexture> color = target(dev, MTLPixelFormatRGBA8Unorm, c.samples);
    id<MTLTexture> result = c.samples > 1 ? target(dev, MTLPixelFormatRGBA8Unorm, 1) : color;
    id<MTLTexture> ds = c.stencil ? target(dev, c.stencil, c.samples) : nil;
    id<MTLBuffer> buffer = [dev newBufferWithLength:ROW*H options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (!color || !result || (c.stencil && !ds) || !buffer.contents || !queue) {
        fprintf(stderr, "error=resources color=%d result=%d ds=%d\n", !!color, !!result, !!ds);
        return 2;
    }
    printf("reported_color=%lu reported_ds=%lu\n", (unsigned long)color.sampleCount,
           (unsigned long)ds.sampleCount);
    memset(buffer.contents, 0xcd, ROW*H);
    for (int pass = 0; pass <= (int)c.split; ++pass) {
        // Use separate command buffers for split mode so the driver cannot fuse the passes.
        const BOOL last = pass == (int)c.split;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = last ? MTLStoreActionStore : MTLStoreActionDontCare;
        if (last && c.samples > 1) {
            rp.colorAttachments[0].resolveTexture = result;
            rp.colorAttachments[0].storeAction = c.keepColor ? MTLStoreActionStoreAndMultisampleResolve
                                                             : MTLStoreActionMultisampleResolve;
        }
        if (c.depth) {
            rp.depthAttachment.texture = ds;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.clearDepth = 1.0;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        }
        if (c.stencil) {
            rp.stencilAttachment.texture = ds;
            rp.stencilAttachment.loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear;
            rp.stencilAttachment.clearStencil = 0;
            rp.stencilAttachment.storeAction = last ? MTLStoreActionDontCare : MTLStoreActionStore;
        }
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        if (!e) { fprintf(stderr, "error=encoder pass=%d %s\n", pass, cb.error.localizedDescription.UTF8String ?: ""); return 2; }
        if (c.stencil && !pass) draw(e, mask, write, shape);
        if (last) draw(e, paint, test, c.stencil ? screen : shape);
        [e endEncoding];
        if (last) {
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            if (!b) { fprintf(stderr, "error=blit\n"); return 2; }
            [b copyFromTexture:result sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                    sourceSize:MTLSizeMake(W,H,1) toBuffer:buffer destinationOffset:0
         destinationBytesPerRow:ROW destinationBytesPerImage:ROW*H];
            [b endEncoding];
        }
        if (cb.error) { fprintf(stderr, "error=encode pass=%d %s\n", pass, cb.error.localizedDescription.UTF8String ?: ""); return 2; }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
            fprintf(stderr, "error=completion pass=%d status=%lu code=%ld %s\n", pass,
                    (unsigned long)cb.status, (long)cb.error.code, cb.error.localizedDescription.UTF8String ?: "");
            return 3;
        }
    }
    return inspect(buffer, c);
}

static int usage(void) {
    fprintf(stderr, "usage: icon_coverage_probe 1|2|4 direct|s8|d32s8|d24s8 "
                    "[--stencil-only] [--split] [--fragmentless] [--store-resolve] [--pixels]\n");
    return 64;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 3 || strlen(argv[1]) != 1 || !strchr("124", argv[1][0])) return usage();
        Case c = {.samples = (NSUInteger)(argv[1][0] - '0')};
        if (!strcmp(argv[2], "s8")) c.stencil = MTLPixelFormatStencil8;
        else if (!strcmp(argv[2], "d32s8")) c.stencil = MTLPixelFormatDepth32Float_Stencil8;
        else if (!strcmp(argv[2], "d24s8")) c.stencil = MTLPixelFormatDepth24Unorm_Stencil8;
        else if (strcmp(argv[2], "direct")) return usage();
        c.depth = c.stencil && c.stencil != MTLPixelFormatStencil8;
        for (int i = 3; i < argc; ++i) {
            if (!strcmp(argv[i], "--pixels")) c.pixels = YES;
            else if (!strcmp(argv[i], "--split") && c.stencil) c.split = YES;
            else if (!strcmp(argv[i], "--fragmentless") && c.stencil) c.fragmentless = YES;
            else if (!strcmp(argv[i], "--stencil-only") && c.depth) c.depth = NO;
            else if (!strcmp(argv[i], "--store-resolve") && c.samples > 1) c.keepColor = YES;
            else return usage();
        }
        setvbuf(stdout, NULL, _IOLBF, 0);
        @try { return run(c, argv[2]); }
        @catch (NSException *ex) { fprintf(stderr, "error=exception %s\n", ex.name.UTF8String); return 2; }
    }
}
