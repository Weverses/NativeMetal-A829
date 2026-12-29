// SPDX-License-Identifier: BSD-2-Clause-Patent
// One full-resolution fetch after a depth-tested, blended MRT prefix. See tail_fetch.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "pm4_a8xx/pm4_a8xx_cabi.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr unsigned width = 3840, height = 2160, inset = 5, samples = 9;

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 p [[position]]; float3 tag [[flat]]; };
vertex Vertex grid(uint id [[vertex_id]], constant float4 *params [[buffer(0)]]) {
    float2 uv = float2(id % 9, id / 9) * 0.125f;
    return {float4(params[0].xy + uv * params[0].zw, params[1].x, 1.f), params[1].yzw};
}
vertex float4 full(uint id [[vertex_id]]) {
    return float4(id == 1 ? 3.f : -1.f, id == 2 ? 3.f : -1.f, 0.f, 1.f);
}
#if SIX && !UNORM
using First = uint4;
#else
using First = half4;
#endif
struct GBuffer {
    First a [[color(0)]];
    half4 b [[color(1)]];
#if SIX
    half4 c [[color(2)]];
    half4 d [[color(3)]];
    half4 e [[color(4)]];
    half4 f [[color(5)]];
#endif
};
fragment GBuffer geometry(Vertex in [[stage_in]]) {
    uint2 p = uint2(in.p.xy);
    uint layer = uint(in.tag.x), cell = uint(in.tag.y), frame = uint(in.tag.z);
    half4 codes = half4(1 + (p.x & 15) + layer, 2 + ((p.y + cell) & 7) + layer,
                        3 + ((p.x ^ p.y) & 15), 4 + (frame & 15) + layer);
    half4 v = codes / 255.h;
#if SIX
#if UNORM
    First a = v;
#else
    First a = uint4(uint(codes.x) << 16, 0, 0, 1);
#endif
    return {a, v, (codes + 3.h) / 255.h, v.yzwx, v.wzyx, (codes + 5.h) / 255.h};
#else
    return {codes, v};
#endif
}
struct Output {
#if SIX
    half4 value [[color(4)]];
#else
    half4 value [[color(2)]];
#endif
};
fragment Output lighting(First a [[color(0)]], half4 b [[color(1)]]
#if SIX
                         , half4 c [[color(2)]], half4 f [[color(5)]]
#endif
#if OVERLAP && SIX
                         , half4 previous [[color(4)]]
#elif OVERLAP
                         , half4 previous [[color(2)]]
#endif
) {
#if SIX
#if UNORM
    half red = a.r;
#else
    half red = half(a.r >> 16) / 255.h;
#endif
    half4 out = half4(red, b.g, c.b, f.a);
#else
    half4 out = half4(a.r / 255.h, b.gba);
#endif
#if OVERLAP
    out.g += previous.g;
#endif
    return {out};
}
)";

static bool complete(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return true;
    NSLog(@"submission: %@", cb.error);
    return false;
}

#ifdef MTLCreateSystemDefaultDevice
// Scope the counters to the same nine submissions as the timing samples.
struct Counts {
    NmPm4PassEmitStats passes{};
    uint64_t vsc = 0, unbinned = 0;
    bool read() {
        auto stats = (decltype(&nm_pm4_a8xx_get_pass_emit_stats))dlsym(bundleLib, "nm_pm4_a8xx_get_pass_emit_stats");
        auto bins = (decltype(&nm_pm4_a8xx_get_hw_vsc_passes))dlsym(bundleLib, "nm_pm4_a8xx_get_hw_vsc_passes");
        auto other = (decltype(&nm_pm4_a8xx_get_hw_vsc_nonvsc_gmem))dlsym(bundleLib, "nm_pm4_a8xx_get_hw_vsc_nonvsc_gmem");
        if (!stats || !bins || !other) {
            fprintf(stderr, "missing A8xx render path counters\n");
            return false;
        }
        stats(&passes);
        vsc = bins();
        unbinned = other();
        return true;
    }
};
#endif

struct Scene {
    bool six, load, overlap, unorm;
    unsigned columns() const { return six ? 10 : 3; }
    unsigned rows() const { return six ? 6 : 3; }
    unsigned cells() const { return six ? 59 : 9; }
    unsigned output() const { return six ? 4 : 2; }

    // Seven layers of local indexed meshes. The last layer extends into the
    // gutters: its far depth passes against Clear(1), but not Load(0.5).
    void draw(id<MTLRenderCommandEncoder> enc, id<MTLBuffer> indices, unsigned frame) const {
        const unsigned w = width / columns(), h = height / rows();
        for (unsigned layer = 0; layer < 7; ++layer) {
            const unsigned pad = layer == 6 ? 0 : inset;
            for (unsigned cell = 0; cell < cells(); ++cell) {
                const unsigned x = (cell % columns()) * w + pad, y = (cell / columns()) * h + pad;
                const float z = layer == 6 ? .75f : (cell & 1) ? .375f : .25f;
                const float params[] = {2.f*x/width - 1, 1 - 2.f*y/height,
                                        2.f*(w - 2*pad)/width, -2.f*(h - 2*pad)/height,
                                        z, float(layer), float(cell), float(frame)};
                [enc setVertexBytes:params length:sizeof(params) atIndex:0];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:indices.length/sizeof(uint16_t)
                                 indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:0];
            }
        }
    }

    bool check(id<MTLDevice> dev, id<MTLCommandQueue> q, MTLRenderPassDescriptor *rp, unsigned frame) const {
        const size_t bytes = width * height * 4;
        auto dst = [dev newBufferWithLength:2*bytes options:MTLResourceStorageModeShared];
        if (!dst.contents) return false;
        auto cb = [q commandBuffer];
        auto blit = [cb blitCommandEncoder];
        for (unsigned i = 0; i < 2; ++i) {
            auto texture = i ? rp.depthAttachment.texture : rp.colorAttachments[output()].texture;
            [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                       sourceSize:MTLSizeMake(width,height,1) toBuffer:dst destinationOffset:i*bytes
           destinationBytesPerRow:width*4 destinationBytesPerImage:bytes];
        }
        [blit endEncoding];
        if (!complete(cb)) return false;

        const auto rgba = static_cast<const uint32_t *>(dst.contents);
        const auto depth = reinterpret_cast<const float *>(rgba + width*height);
        const unsigned w = width / columns(), h = height / rows();
        unsigned wrong = 0, wrongDepth = 0;
        for (unsigned y = 0; y < height; ++y) {
            for (unsigned x = 0; x < width; ++x) {
                const unsigned p = y*width + x, cell = (y/h)*columns() + x/w;
                const bool interior = cell < cells() && x%w >= inset && x%w < w-inset &&
                                      y%h >= inset && y%h < h-inset;
                const bool far = !interior && cell < cells() && !load;
                // Either all six near layers (sum of IDs = 15), only layer 6, or none.
                const unsigned n = interior ? 6 : unsigned(far), sum = interior ? 15 : far ? 6 : 0;
                const unsigned r0 = 1 + (x & 15), z0 = 3 + ((x ^ y) & 15);
                const unsigned r = six ? (n ? r0 + (interior ? 5 : 6) : 0) : n*r0 + sum;
                const unsigned g = n*(2 + ((y + cell) & 7)) + sum + (overlap ? (six ? n*z0 : 32) : 0);
                const unsigned b = n*(z0 + (six ? 3 : 0));
                const unsigned a = n*(4 + (frame & 15) + (six ? 5 : 0)) + sum;
                const uint32_t expected = r | (g << 8) | (b << 16) | (a << 24);
                const float z = interior ? ((cell & 1) ? .375f : .25f) : far ? .75f : load ? .5f : 1.f;
                if (rgba[p] != expected || depth[p] != z) {
                    if (!wrong && !wrongDepth)
                        fprintf(stderr, "first mismatch at %u,%u: %08x depth %.6g expected %08x depth %.6g\n",
                                x, y, rgba[p], depth[p], expected, z);
                    wrong += rgba[p] != expected;
                    wrongDepth += depth[p] != z;
                }
            }
        }
        printf(" pixels=%u wrong=%u wrong_depth=%u\n", width*height, wrong, wrongDepth);
        return !wrong && !wrongDepth;
    }
};

static int run(Scene s) {
    auto dev = MTLCreateSystemDefaultDevice();
    auto q = [dev newCommandQueue];
    if (!q) { fprintf(stderr, "no Metal device/queue\n"); return 3; }
    NSString *src = [NSString stringWithFormat:@"#define SIX %d\n#define OVERLAP %d\n#define UNORM %d\n%@",
                                               s.six, s.overlap, s.unorm, source];
    NSError *err = nil;
    auto lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { NSLog(@"library: %@", err); return 4; }
    auto texture = [&](MTLPixelFormat fmt) {
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:width height:height mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        return [dev newTextureWithDescriptor:td];
    };
    const unsigned mrt = s.six ? 6 : 3;
    const auto first = !s.six ? MTLPixelFormatRGBA16Float : s.unorm ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatR32Uint;
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    auto pd = [MTLRenderPipelineDescriptor new];
    for (unsigned i = 0; i < mrt; ++i) {
        auto a = rp.colorAttachments[i];
        auto c = pd.colorAttachments[i];
        c.pixelFormat = i == 0 ? first : MTLPixelFormatRGBA8Unorm;
        a.texture = texture(c.pixelFormat);
        if (!a.texture) return 5;
        a.loadAction = MTLLoadActionClear;
        a.clearColor = MTLClearColorMake(0, !s.six && i == 2 ? 32./255 : 0, 0, 0);
        a.storeAction = !s.six && i == 0 ? MTLStoreActionDontCare : MTLStoreActionStore;
        if (!s.six && i == 2) c.writeMask = MTLColorWriteMaskNone;
        else if (!s.six || i != 0) {
            c.blendingEnabled = YES;
            c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = MTLBlendFactorOne;
        }
    }
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    auto za = rp.depthAttachment;
    za.texture = texture(pd.depthAttachmentPixelFormat);
    if (!za.texture) return 5;
    za.loadAction = MTLLoadActionClear;
    za.storeAction = MTLStoreActionStore;
    za.clearDepth = s.load ? .5 : 1.;
    if (s.load) {
        auto seed = [MTLRenderPassDescriptor renderPassDescriptor];
        seed.depthAttachment = za;
        auto cb = [q commandBuffer];
        [[cb renderCommandEncoderWithDescriptor:seed] endEncoding];
        if (!complete(cb)) return 6;
        za.loadAction = MTLLoadActionLoad;
    }

    pd.vertexFunction = [lib newFunctionWithName:@"grid"];
    pd.fragmentFunction = [lib newFunctionWithName:@"geometry"];
    auto geometry = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!geometry) { NSLog(@"geometry: %@", err); return 7; }
    pd.vertexFunction = [lib newFunctionWithName:@"full"];
    pd.fragmentFunction = [lib newFunctionWithName:@"lighting"];
    for (unsigned i = 0; i < mrt; ++i) {
        pd.colorAttachments[i].writeMask = i == s.output() ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
        pd.colorAttachments[i].blendingEnabled = NO;
    }
    auto lighting = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!lighting) { NSLog(@"lighting: %@", err); return 7; }
    auto ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual;
    ds.depthWriteEnabled = YES;
    auto depth = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthCompareFunction = MTLCompareFunctionAlways;
    ds.depthWriteEnabled = NO;
    auto readonly = [dev newDepthStencilStateWithDescriptor:ds];
    std::vector<uint16_t> mesh;
    for (unsigned y = 0; y < 8; ++y)
        for (unsigned x = 0; x < 8; ++x)
            for (unsigned k : {0,1,9,1,10,9}) mesh.push_back(y*9+x+k);
    auto indices = [dev newBufferWithBytes:mesh.data() length:mesh.size()*sizeof(uint16_t)
                                  options:MTLResourceStorageModeShared];
    if (!indices || !depth || !readonly) return 8;

    std::vector<double> gpu, wall;
    unsigned warm = 0;
    double warmMs = 0;
#ifdef MTLCreateSystemDefaultDevice
    Counts before, after;
#endif
    while (gpu.size() < samples) @autoreleasepool {
        const bool warming = warm < 3 || warmMs < 120.;
#ifdef MTLCreateSystemDefaultDevice
        if (!warming && gpu.empty() && !before.read()) return 9;
#endif
        auto cb = [q commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setViewport:{0,0,double(width),double(height),0,1}];
        [enc setRenderPipelineState:geometry];
        [enc setDepthStencilState:depth];
        // Warm-up length varies with GPU speed. Give both arms identical measured
        // frames and a different final alpha from every preceding submission.
        s.draw(enc, indices, warming ? 15u : unsigned(gpu.size()));
        [enc setRenderPipelineState:lighting];
        [enc setDepthStencilState:readonly];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        const auto start = std::chrono::steady_clock::now();
        if (!complete(cb)) return 10;
        const double submit = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        const double ms = 1e3*(cb.GPUEndTime - cb.GPUStartTime);
        if (!(cb.GPUStartTime > 0 && ms > 0 && std::isfinite(ms))) {
            fprintf(stderr, "invalid Metal GPU timestamps\n");
            return 11;
        }
        if (warming) { ++warm; warmMs += ms; }
        else { gpu.push_back(ms); wall.push_back(submit); }
    }
#ifdef MTLCreateSystemDefaultDevice
    if (!after.read()) return 9;
#endif
    printf("tail-fetch %ux%u mrt=%u draws=%u c0=%s depth=%s read=%u write=%u warm=%u warm_ms=%.3f frames=%u",
           width, height, mrt, s.cells()*7+1, !s.six ? "rgba16f" : s.unorm ? "rgba8" : "r32u",
           s.load ? "load" : "clear", (s.six ? 39u : 3u) | (s.overlap ? 1u << s.output() : 0u),
           1u << s.output(), warm, warmMs, samples);
    printf(" gpu_samples_ms=");
    for (unsigned i = 0; i < samples; ++i) printf("%s%.3f", i ? "," : "", gpu[i]);
    std::sort(gpu.begin(),gpu.end());
    std::sort(wall.begin(),wall.end());
    printf(" gpu_ms=%.3f submit_wait_ms=%.3f", gpu[samples/2], wall[samples/2]);
#ifdef MTLCreateSystemDefaultDevice
    printf(" gmem=%llu sysmem=%llu vsc=%llu unbinned=%llu",
           after.passes.gmem_emitted-before.passes.gmem_emitted, after.passes.sysmem_emitted-before.passes.sysmem_emitted,
           after.vsc-before.vsc, after.unbinned-before.unbinned);
#else
    printf(" counters=unavailable");
#endif
    return s.check(dev, q, rp, samples-1) ? 0 : 1;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        auto usage = [] {
            fprintf(stderr, "usage: tail_fetch 3|6 clear|load [--overlap] [--unorm (6 only)]\n");
            return 2;
        };
        if (argc < 3 || (strcmp(argv[1],"3") && strcmp(argv[1],"6")) ||
            (strcmp(argv[2],"clear") && strcmp(argv[2],"load"))) return usage();
        Scene scene{!strcmp(argv[1],"6"), !strcmp(argv[2],"load"), false, false};
        for (int i = 3; i < argc; ++i) {
            if (!strcmp(argv[i],"--overlap")) scene.overlap = true;
            else if (scene.six && !strcmp(argv[i],"--unorm")) scene.unorm = true;
            else return usage();
        }
        return run(scene);
    }
}
