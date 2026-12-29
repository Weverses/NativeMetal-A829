// SPDX-License-Identifier: BSD-2-Clause-Patent
// Step-by-step bring-up test of a Metal plug-in on the tablet, loaded in this process only.
//
//   a829-smoke --list
//   a829-smoke --bundle /path/NMAdrenoMetal.bundle --step NAME     one step on the plug-in at that path
//   a829-smoke --system --step NAME                                the same step on the system's own Metal device
//
// The system's plug-in is not touched: every other process keeps it. One step per process, so that a step that upsets the
// GPU is the last line of the log, and because NativeMetal reads its switches once per process. Every result is compared
// with values computed on the CPU. The OPD2515 kernel does not restart a hung GPU, so no step waits for ever.
// SMOKE_REHEARSAL=1 (scripts/host_smoke_rehearsal.sh, on a Mac with a stand-in for the tablet's kernel): nothing runs on a GPU,
// so results are not compared, and the last line says so instead of PASS.
// Exit: 0 pass, 1 wrong result, 2 could not set up, 3 the GPU did not finish in time.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unistd.h>
#include <vector>

@protocol SmokeAcceleratorDevice
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

namespace {

constexpr uint32_t kPanelW = 1680, kPanelH = 2520; // the OPD2515 panel
constexpr double kTimeout = 8.0;

[[noreturn]] void quit(int code, NSString *why) {
    printf("%s: %s\n", code == 1 ? "WRONG" : code == 3 ? "TIMEOUT" : "SETUP", why.UTF8String);
    fflush(stdout);
    _exit(code); // no teardown: it could wait for a GPU that has stopped
}

const bool g_check = getenv("SMOKE_REHEARSAL") == nullptr;
void wrong(NSString *why) {
    if (g_check) quit(1, why);
}

const char *kShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float4 color [[flat]]; float2 uv; };
struct Quad { float4 rect; float4 color; float4 depth; };   // rect: x0 y0 x1 y1 in clip space; depth.x
vertex V quad_vs(uint vid [[vertex_id]], uint iid [[instance_id]], constant Quad *q [[buffer(0)]]) {
    float2 c = float2(vid & 1, vid >> 1);
    V o;
    o.pos = float4(mix(q[iid].rect.xy, q[iid].rect.zw, c), q[iid].depth.x, 1);
    o.color = q[iid].color;
    o.uv = float2(c.x, 1 - c.y);
    return o;
}
fragment float4 color_fs(V in [[stage_in]]) { return in.color; }
fragment float4 fetch_fs(V in [[stage_in]], float4 dst [[color(0)]]) { return dst * 0.5 + in.color * 0.5; }
fragment float4 texel_fs(V in [[stage_in]], texture2d<float> t [[texture(0)]]) { return t.read(uint2(in.pos.xy)); }
fragment float4 lod_fs(V in [[stage_in]], texture2d<float> t [[texture(0)]], constant float &lod [[buffer(0)]]) {
    constexpr sampler s(filter::nearest, mip_filter::nearest);
    return t.sample(s, in.uv, level(lod));
}
kernel void ramp_cs(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i * 3 + 7; }
kernel void half_cs(device float *out [[buffer(0)]], const device float *in [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    half a = half(in[i]); half b = fma(a, half(0.5), half(2.0)); out[i] = float(b);
}
kernel void group_cs(device uint *out [[buffer(0)]], threadgroup uint *tg [[threadgroup(0)]],
                     uint l [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    tg[l] = l + g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = 0;
    for (uint k = 0; k < 64; ++k) sum += tg[(l + k) & 63];
    out[g * 64 + l] = sum;
}
kernel void mip_cs(texture2d<float, access::write> t [[texture(0)]], constant float4 &c [[buffer(0)]],
                   uint2 p [[thread_position_in_grid]]) {
    if (p.x < t.get_width() && p.y < t.get_height()) t.write(c, p);
}
kernel void blur_cs(texture2d<float, access::read> s [[texture(0)]], texture2d<float, access::write> d [[texture(1)]],
                    constant int2 &dir [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float4 a = 0; int2 hi = int2(s.get_width(), s.get_height()) - 1;
    for (int k = -4; k <= 4; ++k) a += s.read(uint2(clamp(int2(p) + dir * k, int2(0), hi)));
    d.write(a / 9.0, p);
}
kernel void inc_cs(device uint *v [[buffer(0)]], uint i [[thread_position_in_grid]]) { v[i] += 1; }
kernel void slow_cs(device uint *v [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint x = v[i];
    for (uint k = 0; k < 200000; ++k) x = x * 1664525u + 1013904223u;
    v[i] = x;
}
)MSL";

// Kept apart from kShaders: a driver that cannot compile these still runs the other steps.
const char *kSimdShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct R { uint width, group, lane, sum, scan, high, first, ballot; };
kernel void simd_cs(device R *out [[buffer(0)]], const device uint *in [[buffer(1)]], uint i [[thread_position_in_grid]],
                    uint w [[threads_per_simdgroup]], uint g [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    const uint x = in[i];
    R r;
    r.width = w; r.group = g; r.lane = l;
    r.sum = simd_sum(x);
    r.scan = simd_prefix_inclusive_sum(x);
    r.high = simd_max(x);
    r.first = simd_broadcast_first(i);
    r.ballot = uint((ulong)(simd_vote::vote_t)simd_ballot((x & 1u) != 0u) & 0xffffffffu);
    out[i] = r;
}
)MSL";
const char *kMatrixShaders = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// 64 x 64, one 8 x 8 block of the result for each threadgroup of one SIMD-group
kernel void matmul_cs(device float *out [[buffer(0)]], const device float *a [[buffer(1)]], const device float *b [[buffer(2)]],
                      uint2 g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 acc(0.0f), x, y;
    for (uint k = 0; k < 8; ++k) {
        simdgroup_load(x, a + g.y * 8 * 64 + k * 8, 64);
        simdgroup_load(y, b + k * 8 * 64 + g.x * 8, 64);
        simdgroup_multiply_accumulate(acc, x, y, acc);
    }
    simdgroup_store(acc, out + g.y * 8 * 64 + g.x * 8, 64);
}
// Each element by itself, as MPS applies its activation functions: a scalar repeated over the matrix, a constant, and the
// two elements the thread holds.
kernel void elements_cs(device float *out [[buffer(0)]], const device float *in [[buffer(1)]], constant float2 &s [[buffer(2)]],
                        uint2 g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 m;
    simdgroup_load(m, in + g.y * 8 * 64 + g.x * 8, 64);
    auto e = m.thread_elements() * s.x + s.y;
    for (uint i = 0; i < 2; ++i) e[i] = e[i] > 0.0f ? e[i] : e[i] * 0.25f;
    m.thread_elements() = e * 0.5f;
    simdgroup_store(m, out + g.y * 8 * 64 + g.x * 8, 64);
}
)MSL";
const char *kBindingShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void bytes_cs(device uchar *o8 [[buffer(0)]], device ushort *o16 [[buffer(1)]], const device uchar *in [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    o8[i] = uchar(in[i] * 3 + 1);
    if (i % 3 == 0) o16[i] = ushort(in[i] * 257u + 5u);
}
struct Args { texture2d<float> t [[id(0)]]; device float4 *out [[id(1)]]; sampler s [[id(2)]]; };
kernel void args_cs(constant Args &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    a.out[i] = a.t.sample(a.s, float2(0.5), level(0));
}
kernel void direct_cs(texture2d<float> t [[texture(0)]], device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = t.read(uint2(i % 4, 0));
}
)MSL";

const char *kArgumentShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Inner { float4 scale [[id(0)]]; device float4 *out [[id(1)]]; };
struct Table {
    array<texture2d<float>, 64> t [[id(0)]];
    texture2d<float, access::write> w [[id(64)]];
    constant Inner *inner [[id(65)]];
    float4 add [[id(66)]];
    sampler s [[id(67)]];
};
kernel void table_cs(constant Table &a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const float4 c = a.t[i].sample(a.s, float2(0.5), level(0)) * a.inner->scale + a.add;
    a.inner->out[i] = c;
    a.w.write(c, uint2(i % 8, i / 8));
}
kernel void chain_cs(constant Table &a [[buffer(3)]], uint i [[thread_position_in_grid]]) {   // t[i].x is (i + 1) / 64
    const uint k = uint(a.t[i].sample(a.s, float2(0.5), level(0)).x * 64.0f + 0.5f) - 1;
    a.inner->out[i] = a.t[63 - k].sample(a.s, float2(0.5), level(0));
}
kernel void follow_cs(device float4 *o [[buffer(0)]], const device float4 *in [[buffer(1)]], texture2d<float> w [[texture(0)]],
                      uint i [[thread_position_in_grid]]) {
    o[i * 2] = in[i];
    o[i * 2 + 1] = w.read(uint2(i % 8, i / 8));
}
struct Corner { float4 pos [[position]]; float2 uv; };
struct VArgs { const device float4 *rect [[id(0)]]; };
struct FArgs { texture2d<float> t [[id(0)]]; constant float4 *tint [[id(1)]]; sampler s [[id(2)]]; };
vertex Corner args_vs(uint v [[vertex_id]], constant VArgs &a [[buffer(0)]]) {
    const float2 c = float2(v & 1, v >> 1);
    return {float4(mix(a.rect->xy, a.rect->zw, c), 0.5, 1), c};
}
fragment float4 args_fs(Corner in [[stage_in]], constant FArgs &a [[buffer(0)]]) { return a.t.sample(a.s, in.uv) * *a.tint; }
)MSL";

struct Quad {
    float rect[4], color[4], depth[4];
};

struct Ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;

    void open(const std::string &bundle) {
        if (bundle.empty()) {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) quit(2, @"the system has no Metal device");
        } else {
            setenv("NATIVE_ADRENO_METAL_FORCE_PUBLISH", "1", 1); // it refuses to publish outside /Library/GPUBundles otherwise
            NSError *err = nil;
            NSBundle *b = [NSBundle bundleWithPath:@(bundle.c_str())];
            if (!b || ![b loadAndReturnError:&err]) quit(2, [NSString stringWithFormat:@"cannot load %s: %@", bundle.c_str(), err]);
            Class cls = b.principalClass;
            if (!cls) quit(2, @"the bundle has no principal class");
            io_service_t port = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
            if (!port) quit(2, @"no IOAccelerator service");
            dev = (id<MTLDevice>)[(id<SmokeAcceleratorDevice>)[cls alloc] initWithAcceleratorPort:port];
            if (!dev) quit(2, @"the plug-in made no device (chip refused, or the kernel's answers did not fit)");
        }
        printf("device: %s\n", dev.name.UTF8String);
        queue = [dev newCommandQueue];
        if (!queue) quit(2, @"no command queue");
    }
    id<MTLFunction> fn(NSString *name) {
        if (!lib) {
            NSError *err = nil;
            lib = [dev newLibraryWithSource:@(kShaders) options:nil error:&err];
            if (!lib) quit(2, [NSString stringWithFormat:@"shader library: %@", err]);
        }
        id<MTLFunction> f = [lib newFunctionWithName:name];
        if (!f) quit(2, [@"no function " stringByAppendingString:name]);
        return f;
    }
    id<MTLComputePipelineState> compute(NSString *name) {
        NSError *err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn(name) error:&err];
        if (!p) quit(2, [NSString stringWithFormat:@"compute pipeline %@: %@", name, err]);
        return p;
    }
    id<MTLRenderPipelineState> render(NSString *fs, MTLPixelFormat color, bool depth = false, uint32_t samples = 1) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = fn(@"quad_vs");
        d.fragmentFunction = fn(fs);
        d.colorAttachments[0].pixelFormat = color;
        if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        d.rasterSampleCount = samples;
        NSError *err = nil;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) quit(2, [NSString stringWithFormat:@"render pipeline %@: %@", fs, err]);
        return p;
    }
    id<MTLBuffer> buffer(size_t bytes, int fill = 0xEE) {
        id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b || !b.contents) quit(2, @"no shared buffer");
        memset(b.contents, fill, bytes);
        return b;
    }
    id<MTLTexture> texture(uint32_t w, uint32_t h, MTLPixelFormat f, MTLTextureUsage usage, uint32_t mips = 1,
                           MTLStorageMode storage = MTLStorageModePrivate) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
        d.mipmapLevelCount = mips;
        d.storageMode = storage;
        d.usage = usage;
        id<MTLTexture> t = [dev newTextureWithDescriptor:d];
        if (!t) quit(2, [NSString stringWithFormat:@"no %ux%u texture", w, h]);
        return t;
    }
    // Commit, wait with a limit, and report an error status. Returns the wall time in milliseconds.
    double run(id<MTLCommandBuffer> cb, const char *what) {
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cb commit];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, int64_t(kTimeout * NSEC_PER_SEC))) != 0)
            quit(3, [NSString stringWithFormat:@"%s did not finish in %.0f s", what, kTimeout]);
        const double ms = double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) / 1e6;
        if (cb.status != MTLCommandBufferStatusCompleted) // an error after seconds is the plug-in's own limit on a stopped GPU
            quit(ms > 4000 ? 3 : 1, [NSString stringWithFormat:@"%s: command buffer status %lu, %@", what, (unsigned long)cb.status, cb.error]);
        return ms;
    }
    // The pixels of `t` (4 bytes each), copied through the GPU into a shared buffer.
    std::vector<uint8_t> read(id<MTLTexture> t, uint32_t level = 0) {
        const uint32_t w = std::max<uint32_t>(1, uint32_t(t.width) >> level), h = std::max<uint32_t>(1, uint32_t(t.height) >> level);
        const uint32_t row = (w * 4u + 255u) & ~255u;
        id<MTLBuffer> b = buffer(size_t(row) * h);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        [e copyFromTexture:t sourceSlice:0 sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                          toBuffer:b destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:size_t(row) * h];
        [e endEncoding];
        run(cb, "read-back");
        std::vector<uint8_t> out(size_t(w) * h * 4u);
        for (uint32_t y = 0; y < h; ++y) memcpy(&out[size_t(y) * w * 4u], (const uint8_t *)b.contents + size_t(y) * row, w * 4u);
        return out;
    }
};

using Pixel = std::function<void(uint32_t x, uint32_t y, float rgba[4])>;

// RGBA8 pixels against `want`, tolerance in 8-bit steps; says where the first difference is and how many there are.
void compare(const char *what, const std::vector<uint8_t> &got, uint32_t w, uint32_t h, int tol, const Pixel &want) {
    if (!g_check) return;
    size_t bad = 0;
    uint32_t bx = 0, by = 0, x0 = w, y0 = h, x1 = 0, y1 = 0;
    uint8_t g[4] = {}, e[4] = {};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float f[4];
            want(x, y, f);
            const uint8_t *p = &got[(size_t(y) * w + x) * 4u];
            bool ok = true;
            uint8_t ex[4];
            for (int c = 0; c < 4; ++c) {
                ex[c] = uint8_t(std::lround(std::clamp(f[c], 0.0f, 1.0f) * 255.0f));
                ok = ok && std::abs(int(p[c]) - int(ex[c])) <= tol;
            }
            if (ok) continue;
            if (bad++ == 0) { bx = x; by = y; memcpy(g, p, 4); memcpy(e, ex, 4); }
            x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y);
        }
    }
    if (bad)
        quit(1, [NSString stringWithFormat:@"%s: %zu of %u pixels wrong, first at %u,%u got %u,%u,%u,%u want %u,%u,%u,%u, box %u,%u-%u,%u",
                                           what, bad, w * h, bx, by, g[0], g[1], g[2], g[3], e[0], e[1], e[2], e[3], x0, y0, x1, y1]);
    printf("  %s: %ux%u pixels right\n", what, w, h);
}

MTLRenderPassDescriptor *pass(id<MTLTexture> c, MTLLoadAction load, MTLClearColor clear = MTLClearColorMake(0, 0, 0, 1)) {
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.colorAttachments[0].texture = c;
    p.colorAttachments[0].loadAction = load;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    p.colorAttachments[0].clearColor = clear;
    return p;
}

const MTLTextureUsage kRt = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

// A grid of flat-coloured cells over a w x h target, `n` x `n`, one instance each: every tile of a GMEM pass sees work.
std::vector<Quad> grid(uint32_t n) {
    std::vector<Quad> q;
    for (uint32_t j = 0; j < n; ++j)
        for (uint32_t i = 0; i < n; ++i)
            q.push_back({{-1 + 2.0f * i / n, 1 - 2.0f * j / n, -1 + 2.0f * (i + 1) / n, 1 - 2.0f * (j + 1) / n},
                         {float(i) / n, float(j) / n, float((i ^ j) & 1), 1},
                         {0.5f, 0, 0, 0}});
    return q;
}
Pixel grid_pixel(uint32_t n, uint32_t w, uint32_t h) {
    return [=](uint32_t x, uint32_t y, float f[4]) {
        const uint32_t i = x * n / w, j = y * n / h;
        f[0] = float(i) / n; f[1] = float(j) / n; f[2] = float((i ^ j) & 1); f[3] = 1;
    };
}

void draw_grid(Ctx &c, id<MTLTexture> rt, uint32_t n, uint32_t draws, MTLLoadAction load) {
    const std::vector<Quad> q = grid(n);
    id<MTLBuffer> b = c.buffer(q.size() * sizeof(Quad));
    memcpy(b.contents, q.data(), q.size() * sizeof(Quad));
    const uint16_t corners[6] = {0, 1, 2, 2, 1, 3};
    id<MTLBuffer> idx = c.buffer(sizeof(corners));
    memcpy(idx.contents, corners, sizeof(corners));
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(rt, load)];
    [e setRenderPipelineState:c.render(@"color_fs", rt.pixelFormat)];
    const uint32_t per = uint32_t(q.size()) / draws;
    for (uint32_t d = 0; d < draws; ++d) {
        const uint32_t first = d * per, count = d + 1 == draws ? uint32_t(q.size()) - first : per;
        [e setVertexBuffer:b offset:first * sizeof(Quad) atIndex:0];
        if (d & 1) // every other draw is an indexed one
            [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:idx indexBufferOffset:0 instanceCount:count];
        else
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:count];
    }
    [e endEncoding];
    printf("  %.2f ms\n", c.run(cb, "grid pass"));
}

// `src` drawn 1:1 into a new RGBA8 target through the texture unit, and that target's pixels.
std::vector<uint8_t> sampled(Ctx &c, id<MTLTexture> src) {
    id<MTLTexture> b = c.texture(uint32_t(src.width), uint32_t(src.height), MTLPixelFormatRGBA8Unorm, kRt);
    const Quad q{{-1, 1, 1, -1}, {0, 0, 0, 1}, {0.5f, 0, 0, 0}};
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(b, MTLLoadActionClear)];
    [e setRenderPipelineState:c.render(@"texel_fs", MTLPixelFormatRGBA8Unorm)];
    [e setVertexBytes:&q length:sizeof(q) atIndex:0];
    [e setFragmentTexture:src atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [e endEncoding];
    c.run(cb, "sampling pass");
    return c.read(b);
}

// 4x: a white quad over grey whose left and right edges cut pixels in half, resolved at the end of the pass.
void msaa_pass(Ctx &c, uint32_t w, uint32_t h) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = 4;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> ms = [c.dev newTextureWithDescriptor:d], rt = c.texture(w, h, MTLPixelFormatRGBA8Unorm, kRt);
    if (!ms) quit(2, @"no 4x texture");
    const uint32_t x0 = w / 4, x1 = w * 3 / 4, y0 = h / 4, y1 = h * 3 / 4;
    const float half = 1.0f / w; // half a pixel in clip space
    const Quad q[2] = {{{-1, 1, 1, -1}, {0.2f, 0.2f, 0.2f, 1}, {0.5f, 0, 0, 0}},
                       {{2.0f * x0 / w - 1 + half, 1 - 2.0f * y0 / h, 2.0f * x1 / w - 1 + half, 1 - 2.0f * y1 / h}, {1, 1, 1, 1}, {0.5f, 0, 0, 0}}};
    MTLRenderPassDescriptor *p = pass(ms, MTLLoadActionClear);
    p.colorAttachments[0].resolveTexture = rt;
    p.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:c.render(@"color_fs", MTLPixelFormatRGBA8Unorm, false, 4)];
    [e setVertexBytes:q length:sizeof(q) atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:2];
    [e endEncoding];
    printf("  %.2f ms\n", c.run(cb, "4x pass"));
    compare("4x resolve", c.read(rt), w, h, 2, [=](uint32_t x, uint32_t y, float f[4]) {
        const bool row = y >= y0 && y < y1;
        const float white = !row || x < x0 || x > x1 ? 0.0f : x == x0 || x == x1 ? 0.5f : 1.0f; // two of the four samples
        f[0] = f[1] = f[2] = 0.2f + 0.8f * white; f[3] = 1;
    });
}

// Four depths in an order in which later quads must lose in places.
void depth_pass(Ctx &c, uint32_t w, uint32_t h) {
    id<MTLTexture> rt = c.texture(w, h, MTLPixelFormatRGBA8Unorm, kRt);
    MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    dd.storageMode = MTLStorageModePrivate;
    dd.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> z = [c.dev newTextureWithDescriptor:dd];
    if (!z) quit(2, @"no depth texture");
    const Quad q[4] = {{{-1, 1, 1, -1}, {0, 0, 1, 1}, {0.9f, 0, 0, 0}},          // far, everywhere: blue
                       {{-0.5f, 0.5f, 0.5f, -0.5f}, {1, 0, 0, 1}, {0.2f, 0, 0, 0}}, // near, middle: red
                       {{-1, 1, 1, -1}, {0, 1, 0, 1}, {0.6f, 0, 0, 0}},          // between: green outside the middle
                       {{-0.25f, 1, 0.25f, -1}, {1, 1, 1, 1}, {0.4f, 0, 0, 0}}};  // behind red, before green: white bars
    id<MTLBuffer> b = c.buffer(sizeof(q));
    memcpy(b.contents, q, sizeof(q));
    MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLess;
    ds.depthWriteEnabled = YES;
    MTLRenderPassDescriptor *p = pass(rt, MTLLoadActionClear);
    p.depthAttachment.texture = z;
    p.depthAttachment.loadAction = MTLLoadActionClear;
    p.depthAttachment.storeAction = MTLStoreActionStore;
    p.depthAttachment.clearDepth = 1.0;
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:c.render(@"color_fs", MTLPixelFormatRGBA8Unorm, true)];
    [e setDepthStencilState:[c.dev newDepthStencilStateWithDescriptor:ds]];
    for (int i = 0; i < 4; ++i) {
        [e setVertexBuffer:b offset:i * sizeof(Quad) atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    }
    [e endEncoding];
    printf("  %.2f ms\n", c.run(cb, "depth pass"));
    compare("depth", c.read(rt), w, h, 1, [=](uint32_t x, uint32_t y, float f[4]) {
        const bool red = x >= w / 4 && x < w * 3 / 4 && y >= h / 4 && y < h * 3 / 4;
        const bool white = x >= w * 3 / 8 && x < w * 5 / 8;
        f[0] = red || white; f[1] = !red; f[2] = !red && white; f[3] = 1;
    });
}

// A pass that takes the GPU tens of milliseconds, into an IOSurface which the CPU reads as soon as the command buffer is
// scheduled (`scheduled`) or merely committed. Metal promises the finished picture in the first case.
void surface_now(Ctx &c, bool scheduled) {
    const uint32_t w = kPanelW, h = kPanelH;
    const size_t row = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, w * 4);
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef) @{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h),
        (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @(row), (id)kIOSurfacePixelFormat: @(uint32_t('BGRA'))});
    if (!s) quit(2, @"no IOSurface");
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = kRt;
    id<MTLTexture> t = [c.dev newTextureWithDescriptor:d iosurface:s plane:0];
    if (!t) quit(2, @"no texture over the IOSurface");
    std::vector<Quad> q(80, Quad{{-1, 1, 1, -1}, {1, 1, 1, 0.5f}, {0.5f, 0, 0, 0}}); // whole-target layers under the grid
    const std::vector<Quad> top = grid(24);
    q.insert(q.end(), top.begin(), top.end());
    id<MTLBuffer> b = c.buffer(q.size() * sizeof(Quad));
    memcpy(b.contents, q.data(), q.size() * sizeof(Quad));
    id<MTLRenderPipelineState> layers = c.render(@"fetch_fs", MTLPixelFormatBGRA8Unorm), cells = c.render(@"color_fs", MTLPixelFormatBGRA8Unorm);
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t, MTLLoadActionClear)];
    [e setRenderPipelineState:layers];
    [e setVertexBuffer:b offset:0 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:80];
    [e setRenderPipelineState:cells];
    [e setVertexBuffer:b offset:80 * sizeof(Quad) atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:top.size()];
    [e endEncoding];
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    [cb commit];
    if (scheduled) [cb waitUntilScheduled];
    std::vector<uint8_t> px(size_t(w) * h * 4);
    IOSurfaceLock(s, kIOSurfaceLockReadOnly, nullptr);
    const bool done = cb.status == MTLCommandBufferStatusCompleted;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t *p = (const uint8_t *)IOSurfaceGetBaseAddress(s) + size_t(y) * row;
        for (uint32_t x = 0; x < w; ++x)
            for (int k = 0; k < 4; ++k) px[(size_t(y) * w + x) * 4 + k] = p[x * 4 + (k == 3 ? 3 : 2 - k)];
    }
    IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, nullptr);
    printf("  read %.2f ms after commit, command buffer %s\n", double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) / 1e6, done ? "completed" : "not marked completed yet");
    compare("read at once", px, w, h, 1, grid_pixel(24, w, h));
}

// 4x colour with a stencil buffer, resolved, in the combinations apps use (storage private or memoryless, stencil alone or
// with depth): a first quad writes 1 into the stencil, a second one is drawn only where it is 1. All edges lie on pixel
// edges, so the picture is the same whether the driver really takes four samples or, as NativeMetal by default, one.
void msaa_stencil(Ctx &c) {
    struct Combo { const char *name; MTLPixelFormat ds; MTLStorageMode color, stencil; uint32_t w = 512, h = 384; MTLPixelFormat cf = MTLPixelFormatRGBA8Unorm; };
    const Combo all[] = {
        {"stencil8 private", MTLPixelFormatStencil8, MTLStorageModePrivate, MTLStorageModePrivate},
        {"stencil8 memoryless", MTLPixelFormatStencil8, MTLStorageModeMemoryless, MTLStorageModeMemoryless},
        {"stencil8 memoryless, colour private", MTLPixelFormatStencil8, MTLStorageModePrivate, MTLStorageModeMemoryless},
        {"depth32f_stencil8 private", MTLPixelFormatDepth32Float_Stencil8, MTLStorageModePrivate, MTLStorageModePrivate},
        {"depth32f_stencil8 memoryless", MTLPixelFormatDepth32Float_Stencil8, MTLStorageModeMemoryless, MTLStorageModeMemoryless},
        {"depth32f_stencil8 memoryless, colour private", MTLPixelFormatDepth32Float_Stencil8, MTLStorageModePrivate, MTLStorageModeMemoryless},
        {"stencil8 private, small R8 colour (Skia's masks)", MTLPixelFormatStencil8, MTLStorageModePrivate, MTLStorageModePrivate, 256, 64, MTLPixelFormatR8Unorm},
        {"stencil8 private, small RGBA8 colour", MTLPixelFormatStencil8, MTLStorageModePrivate, MTLStorageModePrivate, 256, 64},
    };
    std::string failed;
    for (const Combo &k : all) {
        const uint32_t w = k.w, h = k.h;
        const auto target = [&](MTLPixelFormat f, MTLStorageMode m) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
            d.textureType = MTLTextureType2DMultisample;
            d.sampleCount = 4;
            d.storageMode = m;
            d.usage = MTLTextureUsageRenderTarget;
            return [c.dev newTextureWithDescriptor:d];
        };
        id<MTLTexture> ms = target(k.cf, k.color), st = target(k.ds, k.stencil), rt = c.texture(w, h, k.cf, kRt);
        if (!ms || !st) { failed += std::string(" [") + k.name + ": no texture]"; continue; }
        const bool depth = k.ds != MTLPixelFormatStencil8;
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = c.fn(@"quad_vs");
        pd.fragmentFunction = c.fn(@"color_fs");
        pd.colorAttachments[0].pixelFormat = k.cf;
        pd.stencilAttachmentPixelFormat = k.ds;
        if (depth) pd.depthAttachmentPixelFormat = k.ds;
        pd.rasterSampleCount = 4;
        NSError *err = nil;
        id<MTLRenderPipelineState> pipe = [c.dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pipe) { failed += std::string(" [") + k.name + ": pipeline " + err.description.UTF8String + "]"; continue; }
        const auto stencil = [&](MTLCompareFunction f, MTLStencilOperation pass) {
            MTLStencilDescriptor *o = [MTLStencilDescriptor new];
            o.stencilCompareFunction = f;
            o.depthStencilPassOperation = pass;
            MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
            d.frontFaceStencil = d.backFaceStencil = o;
            return [c.dev newDepthStencilStateWithDescriptor:d];
        };
        MTLRenderPassDescriptor *p = pass(ms, MTLLoadActionClear, MTLClearColorMake(0.2, 0.2, 0.2, 1));
        p.colorAttachments[0].resolveTexture = rt;
        p.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        p.stencilAttachment.texture = st;
        p.stencilAttachment.loadAction = MTLLoadActionClear;
        p.stencilAttachment.storeAction = MTLStoreActionDontCare;
        if (depth) {
            p.depthAttachment.texture = st;
            p.depthAttachment.loadAction = MTLLoadActionClear;
            p.depthAttachment.storeAction = MTLStoreActionDontCare;
        }
        const Quad q[2] = {{{-0.5f, 0.5f, 0.5f, -0.5f}, {1, 0, 0, 1}, {0.5f, 0, 0, 0}}, {{-1, 1, 0, -1}, {0, 1, 0, 1}, {0.5f, 0, 0, 0}}};
        id<MTLCommandBuffer> cb = [c.queue commandBuffer];
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
        [e setRenderPipelineState:pipe];
        [e setStencilReferenceValue:1];
        [e setDepthStencilState:stencil(MTLCompareFunctionAlways, MTLStencilOperationReplace)]; // red square, stencil = 1
        [e setVertexBytes:&q[0] length:sizeof(Quad) atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [e setDepthStencilState:stencil(MTLCompareFunctionEqual, MTLStencilOperationKeep)];     // green left half, only inside it
        [e setVertexBytes:&q[1] length:sizeof(Quad) atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [e endEncoding];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];
        [cb commit];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, int64_t(kTimeout * NSEC_PER_SEC))) != 0) quit(3, @"stencil pass did not finish");
        if (cb.status != MTLCommandBufferStatusCompleted) { failed += std::string(" [") + k.name + ": " + cb.error.localizedDescription.UTF8String + "]"; continue; }
        if (!g_check) continue;
        const std::vector<uint8_t> px = sampled(c, rt);
        size_t bad = 0;
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                const bool in = x >= w / 4 && x < w * 3 / 4 && y >= h / 4 && y < h * 3 / 4, left = x < w / 2;
                const int want[3] = {in ? (left ? 0 : 255) : 51, in ? (left ? 255 : 0) : 51, in ? 0 : 51};
                const uint8_t *g = &px[(size_t(y) * w + x) * 4];
                for (int i = 0; i < (k.cf == MTLPixelFormatR8Unorm ? 1 : 3); ++i) if (std::abs(int(g[i]) - want[i]) > 1) { bad++; break; }
            }
        if (bad) failed += std::string(" [") + k.name + ": " + std::to_string(bad) + " pixels wrong]";
        else printf("  %s: right\n", k.name);
    }
    if (!failed.empty()) quit(1, [NSString stringWithFormat:@"%s", failed.c_str()]);
}

// `layers` full-target draws that each read the pixel under them: out = dst / 2 + colour / 2.
void fetch_pass(Ctx &c, uint32_t w, uint32_t h, uint32_t layers) {
    id<MTLTexture> rt = c.texture(w, h, MTLPixelFormatRGBA8Unorm, kRt);
    std::vector<Quad> q;
    float want[4] = {0, 0, 0, 1};
    for (uint32_t i = 0; i < layers; ++i) {
        const float col[4] = {float(i & 1), float((i >> 1) & 1), float((i >> 2) & 1), 1};
        Quad k{{-1, 1, 1, -1}, {}, {0.5f, 0, 0, 0}};
        memcpy(k.color, col, sizeof(col));
        q.push_back(k);
        for (int j = 0; j < 4; ++j) want[j] = std::round((want[j] * 0.5f + col[j] * 0.5f) * 255.0f) / 255.0f;
    }
    id<MTLBuffer> b = c.buffer(q.size() * sizeof(Quad));
    memcpy(b.contents, q.data(), q.size() * sizeof(Quad));
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(rt, MTLLoadActionClear)];
    [e setRenderPipelineState:c.render(@"fetch_fs", MTLPixelFormatRGBA8Unorm)];
    for (uint32_t i = 0; i < layers; ++i) {
        [e setVertexBuffer:b offset:i * sizeof(Quad) atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    }
    [e endEncoding];
    printf("  %.2f ms\n", c.run(cb, "framebuffer-fetch pass"));
    const std::vector<float> f(want, want + 4);
    compare("framebuffer fetch", c.read(rt), w, h, 2, [=](uint32_t, uint32_t, float o[4]) { std::copy(f.begin(), f.end(), o); });
}

struct Step {
    const char *name, *what;
    std::vector<std::pair<const char *, const char *>> env; // NativeMetal's own switches; other plug-ins ignore them
    std::function<void(Ctx &)> body;
};

const std::pair<const char *, const char *> kSysmem{"NATIVE_METAL_FORCE_SYSMEM", "1"};
// Every rule that would move a pass out of tile memory, off. The rehearsal counts the tiles in the command stream: the
// planner's own "gmem" count says what it proposed, not what the emitter did.
#define GMEM_ENV {"NATIVE_METAL_PREFER_GMEM_1X", "1"}, {"NATIVE_METAL_A840_SYSMEM_FIRST", "0"}, \
                 {"NATIVE_METAL_A840_SMALL_PASS_PIXELS", "0"}, {"NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM", "1"}, \
                 {"NM_DISABLE_PRE_VSC_FB_GUARD", "1"}
// NativeMetal draws 2x and 4x passes with one sample on this generation unless told otherwise.
#define REAL_MSAA {"NATIVE_METAL_SINGLE_SAMPLE", "0"}

id<MTLComputePipelineState> kernel_of(Ctx &c, const char *source, NSString *name) {
    NSError *err = nil;
    id<MTLLibrary> lib = [c.dev newLibraryWithSource:@(source) options:nil error:&err];
    if (!lib) quit(2, [NSString stringWithFormat:@"shader library: %@", err]);
    id<MTLComputePipelineState> p = [c.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
    if (!p) quit(2, [NSString stringWithFormat:@"%@: %@", name, err]);
    return p;
}

// SIMD-group operations against the CPU, group by group as the GPU itself numbers its threads.
void simdgroups(Ctx &c) {
    struct R { uint32_t width, group, lane, sum, scan, high, first, ballot; };
    id<MTLComputePipelineState> p = kernel_of(c, kSimdShaders, @"simd_cs");
    for (uint32_t tg : {32u, 96u, 128u}) {
        const uint32_t n = tg * 32;
        id<MTLBuffer> o = c.buffer(n * sizeof(R)), in = c.buffer(n * 4);
        uint32_t *x = (uint32_t *)in.contents;
        for (uint32_t i = 0; i < n; ++i) x[i] = (i * 2654435761u) >> 20;
        id<MTLCommandBuffer> cb = [c.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:o offset:0 atIndex:0];
        [e setBuffer:in offset:0 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [e endEncoding];
        c.run(cb, "simdgroup");
        const R *r = (const R *)o.contents;
        printf("  threadgroups of %u: SIMD-groups of %u, the pipeline says %lu\n", tg, r[0].width, (unsigned long)p.threadExecutionWidth);
        if (r[0].width != 32) wrong([NSString stringWithFormat:@"SIMD-groups of %u threads; MetalPerformanceShaders counts on 32", r[0].width]);
        if (p.threadExecutionWidth != r[0].width) wrong(@"threadExecutionWidth is not the width the kernel sees");
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t base = i / tg * tg;
            uint32_t sum = 0, scan = 0, high = 0, first = ~0u, lowest = ~0u, ballot = 0, members = 0;
            for (uint32_t k = base; k < base + tg; ++k) {
                if (r[k].group != r[i].group) continue;
                ++members;
                sum += x[k];
                if (r[k].lane <= r[i].lane) scan += x[k];
                high = std::max(high, x[k]);
                if (r[k].lane < lowest) { lowest = r[k].lane; first = k; }
                if (r[k].lane < 32 && (x[k] & 1)) ballot |= 1u << r[k].lane;
            }
            if (members > r[i].width || r[i].lane >= r[i].width) wrong([NSString stringWithFormat:@"thread %u: group %u has %u members", i, r[i].group, members]);
            if (r[i].sum != sum || r[i].scan != scan || r[i].high != high || r[i].first != first || r[i].ballot != ballot)
                wrong([NSString stringWithFormat:@"thread %u of %u: sum %u/%u scan %u/%u max %u/%u first %u/%u ballot %08x/%08x (GPU/CPU)", i, tg,
                                                 r[i].sum, sum, r[i].scan, scan, r[i].high, high, r[i].first, first, r[i].ballot, ballot]);
        }
    }
}

void simd_matrix(Ctx &c) {
    const uint32_t n = 64;
    id<MTLBuffer> o = c.buffer(n * n * 4), a = c.buffer(n * n * 4), b = c.buffer(n * n * 4), single = c.buffer(n * n * 4);
    float *fa = (float *)a.contents, *fb = (float *)b.contents;
    const float s[2] = {1.5f, -0.75f};
    for (uint32_t i = 0; i < n * n; ++i) { fa[i] = float(int(i * 37 % 101) - 50) / 16; fb[i] = float(int(i * 53 % 97) - 48) / 16; }
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:kernel_of(c, kMatrixShaders, @"matmul_cs")];
    [e setBuffer:o offset:0 atIndex:0];
    [e setBuffer:a offset:0 atIndex:1];
    [e setBuffer:b offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(n / 8, n / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e setComputePipelineState:kernel_of(c, kMatrixShaders, @"elements_cs")];
    [e setBuffer:single offset:0 atIndex:0];
    [e setBytes:s length:sizeof(s) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(n / 8, n / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    printf("  %.2f ms\n", c.run(cb, "matrix"));
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) {
            float want = 0;
            for (uint32_t k = 0; k < n; ++k) want += fa[y * n + k] * fb[k * n + x];
            const float got = ((float *)o.contents)[y * n + x];
            if (std::fabs(got - want) > 0.01f) wrong([NSString stringWithFormat:@"row %u column %u is %f, want %f", y, x, got, want]);
            const float t = fa[y * n + x] * s[0] + s[1], want1 = (t > 0 ? t : t * 0.25f) * 0.5f, got1 = ((float *)single.contents)[y * n + x];
            if (std::fabs(got1 - want1) > 0.0001f) wrong([NSString stringWithFormat:@"element %u,%u is %f, want %f", y, x, got1, want1]);
        }
    }
}

// Resources the GPU finds only in argument buffers. compute: 64 textures by index, a texture to write, a constant and a
// second argument buffer behind a pointer. render: rectangle, texture and tint of 64 draws. The textures are made resident
// one by one, as part of a heap, and in a residency set. What the first kernel writes is read by the next dispatch and by the
// next encoder of the same command buffer, after the same places were read before it: a cache nobody empties shows up.
void argument_buffers(Ctx &c) {
    const uint32_t n = 64;
    NSError *err = nil;
    id<MTLLibrary> lib = [c.dev newLibraryWithSource:@(kArgumentShaders) options:nil error:&err];
    if (!lib) quit(2, [NSString stringWithFormat:@"shader library: %@", err]);
    id<MTLFunction> table = [lib newFunctionWithName:@"table_cs"], vs = [lib newFunctionWithName:@"args_vs"], fs = [lib newFunctionWithName:@"args_fs"];
    id<MTLComputePipelineState> cp = [c.dev newComputePipelineStateWithFunction:table error:&err];
    id<MTLComputePipelineState> follow = [c.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"follow_cs"] error:&err];
    id<MTLComputePipelineState> chain = [c.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chain_cs"] error:&err];
    if (!cp || !follow || !chain) quit(2, [NSString stringWithFormat:@"compute pipeline: %@", err]);
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    id<MTLSamplerState> smp = [c.dev newSamplerStateWithDescriptor:sd];
    auto colour = [](uint32_t i, uint32_t ch) { return ch == 0 ? float(i + 1) / 64 : ch == 1 ? float(i % 8) / 8 : ch == 2 ? float(i / 8) / 8 : 1.0f; };
    const float scale[4] = {0.5f, 1, 1, 1}, add[4] = {0.25f, 0, 0, 0};
    for (int how = 0; how < 3; ++how) {
        const char *name = how == 0 ? "used one by one" : how == 1 ? "in a heap" : "in a residency set";
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLHeap> heap = nil;
        if (how == 1) {
            const MTLSizeAndAlign sa = [c.dev heapTextureSizeAndAlignWithDescriptor:td];
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
            hd.storageMode = MTLStorageModeShared;
            hd.size = ((sa.size + sa.align - 1) / sa.align * sa.align) * (n + 1);
            heap = [c.dev newHeapWithDescriptor:hd];
            if (!heap) { printf("  %s: not offered\n", name); continue; }
        }
        std::vector<id<MTLTexture>> t(n);
        for (uint32_t i = 0; i < n; ++i) {
            t[i] = heap ? [heap newTextureWithDescriptor:td] : [c.dev newTextureWithDescriptor:td];
            if (!t[i]) quit(2, [NSString stringWithFormat:@"%s: no texture %u", name, i]);
            float px[64];
            for (int k = 0; k < 64; ++k) px[k] = colour(i, k % 4);
            [t[i] replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:px bytesPerRow:64];
        }
        id<MTLResidencySet> set = nil;
        if (how == 2) {
            set = [c.dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
            if (!set) { printf("  %s: not offered\n", name); continue; }
            for (uint32_t i = 0; i < n; ++i) [set addAllocation:t[i]];
            [set commit];
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"   // useHeap: of a render encoder; applications still call it
        auto resident = [&](auto e, auto use) { if (heap) [e useHeap:heap]; else if (!set) for (uint32_t i = 0; i < n; ++i) use(e, t[i]); };
#pragma clang diagnostic pop

        id<MTLArgumentEncoder> ae = [table newArgumentEncoderWithBufferIndex:3], ie = [ae newArgumentEncoderForBufferAtIndex:65];
        if (!ae || !ie) quit(2, @"no argument encoder");
        id<MTLBuffer> ab = c.buffer(ae.encodedLength + 256), ib = c.buffer(ie.encodedLength + 256), out = c.buffer(n * 16);
        id<MTLTexture> w = c.texture(8, 8, MTLPixelFormatRGBA8Unorm, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead);
        [ie setArgumentBuffer:ib offset:256];
        memcpy([ie constantDataAtIndex:0], scale, 16);
        [ie setBuffer:out offset:0 atIndex:1];
        [ae setArgumentBuffer:ab offset:256];
        for (uint32_t i = 0; i < n; ++i) [ae setTexture:t[i] atIndex:i];
        [ae setTexture:w atIndex:64];
        [ae setBuffer:ib offset:256 atIndex:65];
        memcpy([ae constantDataAtIndex:66], add, 16);
        [ae setSamplerState:smp atIndex:67];
        id<MTLCommandBuffer> cb = [c.queue commandBuffer];
        if (set) [cb useResidencySet:set];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        id<MTLBuffer> seen = c.buffer(n * 32 * 3);   // before the write, after it, in the next encoder
        auto look = [&](NSUInteger part) {
            [e setComputePipelineState:follow];
            [e setBuffer:seen offset:part * n * 32 atIndex:0];
            [e setBuffer:out offset:0 atIndex:1];
            [e setTexture:w atIndex:0];
            [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
        };
        look(0);
        [e setComputePipelineState:cp];
        [e setBuffer:ab offset:256 atIndex:3];
        resident(e, [](id<MTLComputeCommandEncoder> x, id<MTLTexture> r) { [x useResource:r usage:MTLResourceUsageRead]; });
        [e useResource:w usage:MTLResourceUsageWrite];
        [e useResource:ib usage:MTLResourceUsageRead];
        [e useResource:out usage:MTLResourceUsageWrite];
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
        look(1);
        [e endEncoding];
        e = [cb computeCommandEncoder];
        look(2);
        [e endEncoding];
        c.run(cb, "argument buffer, compute");
        for (uint32_t i = n * 8; i < n * 24; ++i) {
            const uint32_t k = i / 8 % n, ch = i % 4;
            const float got = ((float *)seen.contents)[i], want = colour(k, ch) * scale[ch] + add[ch];
            if (std::fabs(got - want) > (i & 4 ? 0.003f : 0.0001f))
                wrong([NSString stringWithFormat:@"%s: the %s sees %f in the %s, want %f", name, i < n * 16 ? "next dispatch" : "next encoder", got, i & 4 ? "texture" : "buffer", want]);
        }
        for (uint32_t i = 0; i < n * 4; ++i) {
            const float got = ((float *)out.contents)[i], want = colour(i / 4, i % 4) * scale[i % 4] + add[i % 4];
            if (std::fabs(got - want) > 0.0001f) wrong([NSString stringWithFormat:@"%s: value %u.%u is %f, want %f", name, i / 4, i % 4, got, want]);
        }
        cb = [c.queue commandBuffer];   // the content of one texture chooses the next
        if (set) [cb useResidencySet:set];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:chain];
        [e setBuffer:ab offset:256 atIndex:3];
        resident(e, [](id<MTLComputeCommandEncoder> x, id<MTLTexture> r) { [x useResource:r usage:MTLResourceUsageRead]; });
        [e useResource:ib usage:MTLResourceUsageRead];
        [e useResource:out usage:MTLResourceUsageWrite];
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
        [e endEncoding];
        c.run(cb, "argument buffer, chain");
        for (uint32_t i = 0; i < n * 4; ++i) {
            const float got = ((float *)out.contents)[i], want = colour(63 - i / 4, i % 4);
            if (std::fabs(got - want) > 0.0001f) wrong([NSString stringWithFormat:@"%s: value %u.%u of the chain is %f, want %f", name, i / 4, i % 4, got, want]);
        }
        compare(name, c.read(w), 8, 8, 1, [&](uint32_t x, uint32_t y, float f[4]) { for (int k = 0; k < 4; ++k) f[k] = colour(y * 8 + x, k) * scale[k] + add[k]; });

        MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = vs; rd.fragmentFunction = fs;
        rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> rp = [c.dev newRenderPipelineStateWithDescriptor:rd error:&err];
        if (!rp) quit(2, [NSString stringWithFormat:@"render pipeline: %@", err]);
        id<MTLArgumentEncoder> ve = [vs newArgumentEncoderWithBufferIndex:0], fe = [fs newArgumentEncoderWithBufferIndex:0];
        const NSUInteger vstep = (ve.encodedLength + 255) & ~NSUInteger(255), fstep = (fe.encodedLength + 255) & ~NSUInteger(255);
        id<MTLBuffer> va = c.buffer(vstep * n), fa = c.buffer(fstep * n), data = c.buffer(n * 512);
        for (uint32_t i = 0; i < n; ++i) {
            const float x = float(i % 8), y = float(i / 8), rect[4] = {-1 + x / 4, 1 - y / 4, -1 + (x + 1) / 4, 1 - (y + 1) / 4}, tint[4] = {1, 0.5f, 1, 1};
            memcpy((char *)data.contents + i * 512, rect, 16);
            memcpy((char *)data.contents + i * 512 + 256, tint, 16);
            [ve setArgumentBuffer:va offset:i * vstep];
            [ve setBuffer:data offset:i * 512 atIndex:0];
            [fe setArgumentBuffer:fa offset:i * fstep];
            [fe setTexture:t[i] atIndex:0];
            [fe setBuffer:data offset:i * 512 + 256 atIndex:1];
            [fe setSamplerState:smp atIndex:2];
        }
        id<MTLTexture> rt = c.texture(256, 256, MTLPixelFormatRGBA8Unorm, kRt);
        cb = [c.queue commandBuffer];
        if (set) [cb useResidencySet:set];
        id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:pass(rt, MTLLoadActionClear)];
        [r setRenderPipelineState:rp];
        resident(r, [](id<MTLRenderCommandEncoder> x, id<MTLTexture> q) { [x useResource:q usage:MTLResourceUsageRead stages:MTLRenderStageFragment]; });
        [r useResource:data usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
        for (uint32_t i = 0; i < n; ++i) {
            [r setVertexBuffer:va offset:i * vstep atIndex:0];
            [r setFragmentBuffer:fa offset:i * fstep atIndex:0];
            [r drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
        [r endEncoding];
        c.run(cb, "argument buffer, render");
        compare(name, c.read(rt), 256, 256, 1, [&](uint32_t x, uint32_t y, float f[4]) {
            for (int k = 0; k < 4; ++k) f[k] = colour(y / 32 * 8 + x / 32, k) * (k == 1 ? 0.5f : 1.0f);
        });
    }
}

// Exercise the dynamic offsets that our compiler already reads from slot 31.
// Cases based on sqlsec's probes/threadgroup_memory.mm, with sparse Metal
// indices, unused encoder state and the last word of both allocations checked.
void threadgroup_layouts(Ctx &c) {
    const char *msl = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void two_regions(threadgroup uint *a [[threadgroup(5)]],
                        threadgroup uint *b [[threadgroup(2)]],
                        constant uint2 &ends [[buffer(0)]], device uint4 *out [[buffer(1)]],
                        uint i [[thread_index_in_threadgroup]]) {
    a[i] = 1000+i;
    a[ends.x+i] = 2000+i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    b[i] = 3000+i;
    b[ends.y+i] = 4000+i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j = (i + 1) & 15;
    out[i] = uint4(a[j], a[ends.x+j], b[j], b[ends.y+j]);
}
)MSL";
    const uint32_t cases[][2] = {{4096,1024}, {6144,1024}, {5120,2048}, {128,32640}, {6144,1024}, {4096,1024}};
    id<MTLBuffer> result = c.buffer(sizeof(cases)/sizeof(cases[0]) * 256);
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:kernel_of(c, msl, @"two_regions")];
    [e setThreadgroupMemoryLength:1024 atIndex:0]; // unused, even at the 32 KiB boundary
    unsigned offset = 0;
    for (const auto &sizes : cases) {
        uint32_t ends[] = {sizes[0]/4-16, sizes[1]/4-16};
        [e setThreadgroupMemoryLength:sizes[0] atIndex:5];
        [e setThreadgroupMemoryLength:sizes[1] atIndex:2];
        [e setBytes:ends length:sizeof(ends) atIndex:0];
        [e setBuffer:result offset:offset atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];
        offset += 256;
    }
    [e endEncoding];
    c.run(cb, "two threadgroup regions");
    for (unsigned i = 0; i < offset/4; ++i) {
        unsigned want = 1000 * (1 + i%4) + ((i/4+1)&15);
        unsigned got = ((uint32_t *)result.contents)[i];
        if (got != want) wrong([NSString stringWithFormat:@"threadgroup dispatch %u word %u: %u != %u", i/64,i%64,got,want]);
    }
}

// Check physical slices on the original texture, independently of the shader's view.
void mip_slices(Ctx &c, bool volume) {
    const char *msl = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void layers(texture2d_array<float, access::write> t [[texture(1)]], uint i [[thread_position_in_grid]]) {
    uint m = i & 3, z = (i >> 2) & 1;
    uint2 p((i >> 3) & 7, i >> 6);
    t.write(float4(16+m+8*z, p.x, p.y, 255)/255.f, p, z, m);
}
kernel void voxels(texture3d<float, access::write> t [[texture(1)]], uint i [[thread_position_in_grid]]) {
    uint m = i & 3, z = ((i >> 2) & 1) * ((16u >> m)-1);
    uint2 p((i >> 3) & 7, i >> 6);
    t.write(float4(16+m+8*z, p.x, p.y, 255)/255.f, uint3(p,z), m);
}
)MSL";
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                width:128 height:128 mipmapped:NO];
    d.textureType = volume ? MTLTextureType3D : MTLTextureType2DArray;
    d.arrayLength = volume ? 1 : 4;
    d.depth = volume ? 16 : 1;
    d.mipmapLevelCount = volume ? 4 : 5;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> root = [c.dev newTextureWithDescriptor:d];
    id<MTLTexture> t = volume ? root : [root newTextureViewWithPixelFormat:d.pixelFormat textureType:d.textureType
                                                                   levels:NSMakeRange(1,4) slices:NSMakeRange(1,2)];
    if (!t) quit(2, @"mip slice texture or view");
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:kernel_of(c, msl, volume ? @"voxels" : @"layers")];
    [e setTexture:t atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [e endEncoding];
    id<MTLBuffer> buf = c.buffer(8 * 2048);
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (unsigned m = 0; m < 4; ++m) for (unsigned k = 0; k < 2; ++k) {
        unsigned z = volume ? k*((16u >> m)-1) : 0;
        [blit copyFromTexture:root sourceSlice:volume ? 0 : k+1 sourceLevel:volume ? m : m+1
                 sourceOrigin:MTLOriginMake(0,0,z) sourceSize:MTLSizeMake(8,8,1)
                     toBuffer:buf destinationOffset:(m*2+k)*2048 destinationBytesPerRow:256 destinationBytesPerImage:2048];
    }
    [blit endEncoding];
    c.run(cb, "mip slices");
    for (unsigned m = 0; m < 4; ++m) for (unsigned k = 0; k < 2; ++k) {
        unsigned z = volume ? k*((16u >> m)-1) : k;
        for (unsigned y = 0; y < 8; ++y) for (unsigned x = 0; x < 8; ++x) {
            auto p = (const uint8_t *)buf.contents + (2*m+k)*2048 + y*256 + x*4;
            if (p[0] != 16+m+8*z || p[1] != x || p[2] != y || p[3] != 255)
                wrong([NSString stringWithFormat:@"mip %u z %u (%u,%u): got %u,%u,%u,%u", m,z,x,y,p[0],p[1],p[2],p[3]]);
        }
    }
}

// Exercise explicit LOD stores, not per-level views. Inspired by sqlsec/Snapdragon-Hackintosh
// tools/stage4-native-metal/probes/mip_writes.mm (MIT). Read back through blits, not the shader.
void mip_writes(Ctx &c, unsigned count, bool swap, bool argbuf, unsigned indirect = 0) {
    constexpr unsigned slots[] = {0, 3, 7, 11, 15, 21, 32, 65};
    NSMutableString *msl = [NSMutableString stringWithString:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct Input { texture2d<float, access::read> src [[id(0)]]; };\n"];
    if (indirect) {
        [msl appendString:@"struct Output {"];
        for (unsigned j = 0; j < indirect; ++j)
            [msl appendFormat:@"texture2d<float, access::write> t%u [[id(%u)]];", j, j];
        [msl appendString:@"};\n"];
    }
    for (unsigned f = 0; f <= unsigned(swap); ++f) {
        [msl appendFormat:@"kernel void store%u(", f];
        if (argbuf) [msl appendString:@"constant Input &a [[buffer(3)]], "];
        if (indirect) [msl appendString:@"constant Output &dst [[buffer(4)]], "];
        for (unsigned j = indirect; j < count; ++j)
            [msl appendFormat:@"texture2d<float, access::write> t%u [[texture(%u)]], ", j, slots[j]];
        // Even passes include a different mip in each adjacent lane; the second
        // pipeline uses a uniform level per workgroup and reverses the bindings.
        [msl appendString:@"uint i [[thread_position_in_grid]]) {"];
        [msl appendString:f ? @"uint m = i >> 6; uint2 p = uint2(i & 7, (i >> 3) & 7);"
                            : @"uint m = i & 3; uint2 p = uint2((i >> 2) & 7, i >> 5);"];
        [msl appendString:argbuf ? @"float b = a.src.read(uint2(0)).r;" : @"float b = 0.0f;"];
        for (unsigned k = 0; k < count; ++k) {
            unsigned j = f ? count - 1 - k : k;
            if (j < indirect) [msl appendString:@"dst."];
            [msl appendFormat:@"t%u.write(float4(b + float(%uu+m)/255.f, float2(p)/255.f, 1), p, m);", j, 32*(1+f)+j];
        }
        [msl appendString:@"}\n"];
    }
    NSError *err = nil;
    c.lib = [c.dev newLibraryWithSource:msl options:nil error:&err];
    if (!c.lib) quit(2, [NSString stringWithFormat:@"mip library: %@", err]);
    id<MTLComputePipelineState> first = c.compute(@"store0"), second = swap ? c.compute(@"store1") : nil;
    id<MTLTexture> src = nil;
    id<MTLBuffer> args = nil;
    if (argbuf) {
        src = c.texture(1, 1, MTLPixelFormatRGBA8Unorm, MTLTextureUsageShaderRead, 1, MTLStorageModeShared);
        const uint8_t colour[] = {100, 0, 0, 255};
        [src replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:colour bytesPerRow:4];
        id<MTLArgumentEncoder> ae = [c.fn(@"store0") newArgumentEncoderWithBufferIndex:3];
        if (!ae) quit(2, @"mip argument encoder");
        args = c.buffer(ae.encodedLength);
        [ae setArgumentBuffer:args offset:0];
        [ae setTexture:src atIndex:0];
    }
    id<MTLArgumentEncoder> outEncoder = nil;
    id<MTLBuffer> outArgs = nil;
    if (indirect) {
        outEncoder = [c.fn(@"store0") newArgumentEncoderWithBufferIndex:4];
        if (!outEncoder) quit(2, @"mip output argument encoder");
        outArgs = c.buffer(outEncoder.encodedLength);
        [outEncoder setArgumentBuffer:outArgs offset:0];
    }
    std::vector<id<MTLTexture>> tex(count);
    for (auto &t : tex) t = c.texture(128, 128, MTLPixelFormatRGBA8Unorm, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 5);
    for (unsigned pass = 0; pass < (swap ? 4u : 1u); ++pass) @autoreleasepool {
        id<MTLCommandBuffer> cb = [c.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:first];
        // Texture 114 would occupy descriptor 146, the first borrowed
        // range in an eight-output kernel. It is bound but not declared.
        if (count == 8) [e setTexture:tex[0] atIndex:114];
        if (args) {
            [e setBuffer:args offset:0 atIndex:3];
            [e useResource:src usage:MTLResourceUsageRead];
        }
        const unsigned base = pass >= 2 ? 1 : 0;
        for (unsigned j = 0; j < count; ++j) {
            id<MTLTexture> t = tex[(j + pass) % count];
            if (base) t = [t newTextureViewWithPixelFormat:t.pixelFormat textureType:t.textureType
                                                     levels:NSMakeRange(base, 4) slices:NSMakeRange(0, 1)];
            if (!t) quit(2, @"mip texture view");
            if (j < indirect) {
                [outEncoder setTexture:t atIndex:j];
                [e useResource:t usage:MTLResourceUsageWrite];
            } else {
                [e setTexture:t atIndex:slots[j]];
            }
        }
        if (indirect) [e setBuffer:outArgs offset:0 atIndex:4];
        for (unsigned f = 0; f <= pass % 2; ++f) {
            if (f) [e setComputePipelineState:second];
            [e dispatchThreadgroups:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        [e endEncoding];
        id<MTLBuffer> dst = c.buffer(count * 4 * 2048);
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (unsigned j = 0; j < count; ++j)
            for (unsigned m = 0; m < 4; ++m)
                [blit copyFromTexture:tex[(j+pass)%count] sourceSlice:0 sourceLevel:base+m sourceOrigin:MTLOriginMake(0,0,0)
                           sourceSize:MTLSizeMake(8,8,1) toBuffer:dst destinationOffset:(4*j+m)*2048
                  destinationBytesPerRow:256 destinationBytesPerImage:2048];
        [blit endEncoding];
        c.run(cb, "dynamic mip writes");
        unsigned bad = 0;
        for (unsigned j = 0; j < count; ++j) for (unsigned m = 0; m < 4; ++m) {
            unsigned expected = (argbuf ? 100 : 0) + 32*(1+pass%2) + j + m;
            for (unsigned y = 0; y < 8; ++y) for (unsigned x = 0; x < 8; ++x) {
                auto p = (const uint8_t *)dst.contents + (4*j+m)*2048 + y*256 + x*4;
                if (p[0] == expected && p[1] == x && p[2] == y && p[3] == 255) continue;
                if (bad++ < 2) printf("  texture %u level %u (%u,%u): expected %u got %u,%u,%u,%u\n", j, base+m,x,y,expected,p[0],p[1],p[2],p[3]);
            }
        }
        printf("  textures=%u cycle=%u base=%u bad=%u/%u\n", count, pass, base, bad, count*256);
        if (bad) wrong(@"dynamic mip writes");
    }
}

// Bytes and half words next to each other, written by different threads: nobody may disturb a neighbour.
void small_writes(Ctx &c) {
    const uint32_t n = 65536;
    id<MTLBuffer> o8 = c.buffer(n), o16 = c.buffer(n * 2), in = c.buffer(n);
    for (uint32_t i = 0; i < n; ++i) { ((uint8_t *)in.contents)[i] = uint8_t(i * 7 + i / 256); ((uint16_t *)o16.contents)[i] = 0xABCD; }
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:kernel_of(c, kBindingShaders, @"bytes_cs")];
    [e setBuffer:o8 offset:0 atIndex:0];
    [e setBuffer:o16 offset:0 atIndex:1];
    [e setBuffer:in offset:0 atIndex:2];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    c.run(cb, "bytes");
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t x = ((uint8_t *)in.contents)[i];
        if (((uint8_t *)o8.contents)[i] != uint8_t(x * 3 + 1)) wrong([NSString stringWithFormat:@"byte %u is %u", i, ((uint8_t *)o8.contents)[i]]);
        const uint16_t want = i % 3 == 0 ? uint16_t(x * 257u + 5u) : 0xABCD;
        if (((uint16_t *)o16.contents)[i] != want) wrong([NSString stringWithFormat:@"half word %u is %04x, want %04x", i, ((uint16_t *)o16.contents)[i], want]);
    }
}

// Every dispatch of one encoder gets another texture, bound directly and through an argument buffer. A GPU that keeps an
// old descriptor in its cache returns the colour of an earlier one.
void switching(Ctx &c) {
    const uint32_t n = 96;
    std::vector<id<MTLTexture>> t(n);
    std::vector<float> want(n * 4);
    for (uint32_t i = 0; i < n; ++i) {
        t[i] = c.texture(4, 4, MTLPixelFormatRGBA32Float, MTLTextureUsageShaderRead, 1, MTLStorageModeShared);
        float px[64];
        for (int k = 0; k < 16; ++k) for (int ch = 0; ch < 4; ++ch) px[k * 4 + ch] = float(i * 4 + ch + 1);
        [t[i] replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:px bytesPerRow:64];
        for (int ch = 0; ch < 4; ++ch) want[i * 4 + ch] = float(i * 4 + ch + 1);
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [c.dev newLibraryWithSource:@(kBindingShaders) options:nil error:&err];
    if (!lib) quit(2, [NSString stringWithFormat:@"shader library: %@", err]);
    id<MTLFunction> af = [lib newFunctionWithName:@"args_cs"];
    id<MTLComputePipelineState> args = [c.dev newComputePipelineStateWithFunction:af error:&err];
    id<MTLComputePipelineState> direct = [c.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"direct_cs"] error:&err];
    if (!args || !direct) quit(2, [NSString stringWithFormat:@"pipelines: %@", err]);
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    id<MTLSamplerState> smp = [c.dev newSamplerStateWithDescriptor:sd];
    id<MTLArgumentEncoder> ae = [af newArgumentEncoderWithBufferIndex:0];
    const NSUInteger step = (ae.encodedLength + 255) & ~NSUInteger(255);
    id<MTLBuffer> ab = c.buffer(uint32_t(step * n)), oa = c.buffer(n * 256), od = c.buffer(n * 256);
    for (uint32_t i = 0; i < n; ++i) {
        [ae setArgumentBuffer:ab offset:i * step];
        [ae setTexture:t[i] atIndex:0];
        [ae setBuffer:oa offset:i * 256 atIndex:1];
        [ae setSamplerState:smp atIndex:2];
    }
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:direct];
    for (uint32_t i = 0; i < n; ++i) {
        [e setTexture:t[i] atIndex:0];
        [e setBuffer:od offset:i * 256 atIndex:0];
        [e dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    }
    [e setComputePipelineState:args];
    for (uint32_t i = 0; i < n; ++i) [e useResource:t[i] usage:MTLResourceUsageRead];
    [e useResource:oa usage:MTLResourceUsageWrite];
    for (uint32_t i = 0; i < n; ++i) {
        [e setBuffer:ab offset:i * step atIndex:0];
        [e dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    }
    [e endEncoding];
    printf("  %.2f ms\n", c.run(cb, "switching"));
    for (id<MTLBuffer> o : {od, oa}) {
        for (uint32_t i = 0; i < n; ++i) {
            for (int k = 0; k < 16; ++k) {
                const float got = ((float *)((char *)o.contents + i * 256))[k];
                if (got != want[i * 4 + k % 4]) wrong([NSString stringWithFormat:@"%s: dispatch %u read %f, want %f", o == od ? "bound directly" : "argument buffer", i, got, want[i * 4 + k % 4]]);
            }
        }
    }
}

std::vector<Step> steps() {
    return {
        {"open", "load the plug-in, open the kernel, make a queue (no GPU work)", {}, [](Ctx &c) {
             printf("  registry 0x%llx, unified %d, max buffer %lu MiB, working set %llu MiB\n", c.dev.registryID, c.dev.hasUnifiedMemory,
                    (unsigned long)(c.dev.maxBufferLength >> 20), c.dev.recommendedMaxWorkingSetSize >> 20);
         }},
        {"fill", "blit: fill a buffer", {}, [](Ctx &c) {
             id<MTLBuffer> b = c.buffer(65536 + 64);
             id<MTLCommandBuffer> cb = [c.queue commandBuffer];
             id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
             [e fillBuffer:b range:NSMakeRange(0, 65536) value:0xA5];
             [e endEncoding];
             printf("  %.2f ms\n", c.run(cb, "fill"));
             const uint8_t *p = (const uint8_t *)b.contents;
             for (size_t i = 0; i < 65536 + 64; ++i)
                 if (p[i] != (i < 65536 ? 0xA5 : 0xEE)) wrong([NSString stringWithFormat:@"byte %zu is 0x%02x", i, p[i]]);
         }},
        {"copy", "blit: buffer to buffer, buffer to texture and back", {}, [](Ctx &c) {
             const uint32_t w = 257, h = 129, row = 1280;
             id<MTLBuffer> src = c.buffer(size_t(row) * h), dst = c.buffer(size_t(row) * h);
             uint8_t *s = (uint8_t *)src.contents;
             for (size_t i = 0; i < size_t(row) * h; ++i) s[i] = uint8_t(i * 31 + (i >> 8));
             id<MTLTexture> t = c.texture(w, h, MTLPixelFormatRGBA8Unorm, MTLTextureUsageShaderRead);
             id<MTLCommandBuffer> cb = [c.queue commandBuffer];
             id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
             [e copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:size_t(row) * h];
             [e copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:size_t(row) * h sourceSize:MTLSizeMake(w, h, 1)
                       toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
             [e endEncoding];
             printf("  %.2f ms\n", c.run(cb, "copy"));
             if (memcmp(src.contents, dst.contents, size_t(row) * h) != 0) wrong(@"buffer copy differs");
             const std::vector<uint8_t> got = c.read(t);
             for (uint32_t y = 0; y < h; ++y)
                 if (memcmp(&got[size_t(y) * w * 4], s + size_t(y) * row, w * 4) != 0) wrong([NSString stringWithFormat:@"texture row %u differs", y]);
         }},
        {"compute", "compute: integers, half floats", {}, [](Ctx &c) {
             const uint32_t n = 4096;
             id<MTLBuffer> o = c.buffer(n * 4), in = c.buffer(n * 4), hf = c.buffer(n * 4);
             for (uint32_t i = 0; i < n; ++i) ((float *)in.contents)[i] = float(i % 512) * 0.25f;
             id<MTLCommandBuffer> cb = [c.queue commandBuffer];
             id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
             [e setComputePipelineState:c.compute(@"ramp_cs")];
             [e setBuffer:o offset:0 atIndex:0];
             [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
             [e setComputePipelineState:c.compute(@"half_cs")];
             [e setBuffer:hf offset:0 atIndex:0];
             [e setBuffer:in offset:0 atIndex:1];
             [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
             [e endEncoding];
             printf("  %.2f ms\n", c.run(cb, "compute"));
             for (uint32_t i = 0; i < n; ++i) {
                 if (((uint32_t *)o.contents)[i] != i * 3 + 7) wrong([NSString stringWithFormat:@"ramp[%u] = %u", i, ((uint32_t *)o.contents)[i]]);
                 const float want = float(i % 512) * 0.125f + 2.0f, got = ((float *)hf.contents)[i];
                 if (std::fabs(got - want) > 0.07f) wrong([NSString stringWithFormat:@"half[%u] = %f, want %f", i, got, want]);
             }
         }},
        {"threadgroup", "compute: threadgroup memory and barrier", {}, [](Ctx &c) {
             const uint32_t groups = 256;
             id<MTLBuffer> o = c.buffer(groups * 64 * 4);
             id<MTLCommandBuffer> cb = [c.queue commandBuffer];
             id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
             [e setComputePipelineState:c.compute(@"group_cs")];
             [e setBuffer:o offset:0 atIndex:0];
             [e setThreadgroupMemoryLength:64 * 4 atIndex:0];
             [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
             [e endEncoding];
             printf("  %.2f ms\n", c.run(cb, "threadgroup"));
             for (uint32_t i = 0; i < groups * 64; ++i) {
                 const uint32_t want = 2016 + 64 * (i / 64), got = ((uint32_t *)o.contents)[i];
                 if (got != want) wrong([NSString stringWithFormat:@"sum[%u] = %u, want %u", i, got, want]);
             }
         }},
        {"threadgroup-layouts", "sparse dynamic regions, same total and 32 KiB boundary", {}, threadgroup_layouts},
        {"small-writes", "compute: neighbouring bytes and half words", {}, small_writes},
        {"switching", "compute: another texture for each of 96 dispatches, bound directly and in argument buffers", {}, switching},
        {"argument-buffers", "compute and render: textures, buffers and samplers found only in argument buffers", {}, argument_buffers},
        {"simdgroup", "compute: SIMD-group sums, scans, votes", {}, simdgroups},
        {"simd-matrix", "compute: 64 x 64 matrices in 8 x 8 SIMD-group blocks, and their elements one by one", {}, simd_matrix},
        {"clear", "render: clear only, system memory", {kSysmem}, [](Ctx &c) {
             id<MTLTexture> t = c.texture(130, 70, MTLPixelFormatRGBA8Unorm, kRt);
             id<MTLCommandBuffer> cb = [c.queue commandBuffer];
             [[cb renderCommandEncoderWithDescriptor:pass(t, MTLLoadActionClear, MTLClearColorMake(0.2, 0.4, 0.6, 1))] endEncoding];
             printf("  %.2f ms\n", c.run(cb, "clear"));
             compare("clear", c.read(t), 130, 70, 1, [](uint32_t, uint32_t, float f[4]) { f[0] = 0.2f; f[1] = 0.4f; f[2] = 0.6f; f[3] = 1; });
         }},
        {"draw", "render: first draws, small, system memory", {kSysmem}, [](Ctx &c) {
             id<MTLTexture> t = c.texture(256, 256, MTLPixelFormatRGBA8Unorm, kRt);
             draw_grid(c, t, 8, 1, MTLLoadActionClear);
             compare("grid", c.read(t), 256, 256, 1, grid_pixel(8, 256, 256));
         }},
        {"draw-panel", "render: panel size, system memory", {kSysmem}, [](Ctx &c) {
             id<MTLTexture> t = c.texture(kPanelW, kPanelH, MTLPixelFormatRGBA8Unorm, kRt);
             draw_grid(c, t, 24, 9, MTLLoadActionClear);
             compare("grid", c.read(t), kPanelW, kPanelH, 1, grid_pixel(24, kPanelW, kPanelH));
         }},
        {"sample", "render: read a compressed (UBWC) target in the next pass", {kSysmem}, [](Ctx &c) {
             id<MTLTexture> a = c.texture(1024, 768, MTLPixelFormatRGBA8Unorm, kRt);
             draw_grid(c, a, 16, 3, MTLLoadActionClear);
             compare("sampled", sampled(c, a), 1024, 768, 1, grid_pixel(16, 1024, 768));
         }},
        {"formats", "the same in the desktop's other colour formats", {kSysmem}, [](Ctx &c) {
             const std::pair<const char *, MTLPixelFormat> all[] = {{"BGRA8", MTLPixelFormatBGRA8Unorm}, {"BGRA8 sRGB", MTLPixelFormatBGRA8Unorm_sRGB},
                 {"RGB10A2", MTLPixelFormatRGB10A2Unorm}, {"BGR10A2", MTLPixelFormatBGR10A2Unorm}, {"RGBA16F", MTLPixelFormatRGBA16Float}};
             for (const auto &f : all) {
                 id<MTLTexture> a = c.texture(640, 480, f.second, kRt);
                 draw_grid(c, a, 16, 3, MTLLoadActionClear);
                 compare(f.first, sampled(c, a), 640, 480, 2, grid_pixel(16, 640, 480));
             }
         }},
        {"surface", "an IOSurface: the GPU draws and the CPU reads, then the other way round", {kSysmem}, [](Ctx &c) {
             const uint32_t w = kPanelW, h = kPanelH;
             const size_t row = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, w * 4);
             IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef) @{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h),
                 (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @(row), (id)kIOSurfacePixelFormat: @(uint32_t('BGRA'))});
             if (!s) quit(2, @"no IOSurface");
             MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
             d.storageMode = MTLStorageModeShared;
             d.usage = kRt;
             id<MTLTexture> t = [c.dev newTextureWithDescriptor:d iosurface:s plane:0];
             if (!t) quit(2, @"no texture over the IOSurface");
             draw_grid(c, t, 24, 9, MTLLoadActionClear);
             std::vector<uint8_t> px(size_t(w) * h * 4);
             IOSurfaceLock(s, kIOSurfaceLockReadOnly, nullptr);
             for (uint32_t y = 0; y < h; ++y) {
                 const uint8_t *p = (const uint8_t *)IOSurfaceGetBaseAddress(s) + size_t(y) * row;
                 for (uint32_t x = 0; x < w; ++x)
                     for (int k = 0; k < 4; ++k) px[(size_t(y) * w + x) * 4 + k] = p[x * 4 + (k == 3 ? 3 : 2 - k)];
             }
             IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, nullptr);
             compare("drawn by the GPU", px, w, h, 1, grid_pixel(24, w, h));
             IOSurfaceLock(s, 0, nullptr);
             for (uint32_t y = 0; y < h; ++y) {
                 uint8_t *p = (uint8_t *)IOSurfaceGetBaseAddress(s) + size_t(y) * row;
                 for (uint32_t x = 0; x < w; ++x) { p[x * 4] = uint8_t(x); p[x * 4 + 1] = uint8_t(y); p[x * 4 + 2] = uint8_t(x ^ y); p[x * 4 + 3] = 255; }
             }
             IOSurfaceUnlock(s, 0, nullptr);
             compare("written by the CPU", sampled(c, t), w, h, 1, [](uint32_t x, uint32_t y, float f[4]) {
                 f[0] = float((x ^ y) & 255) / 255; f[1] = float(y & 255) / 255; f[2] = float(x & 255) / 255; f[3] = 1;
             });
         }},
        {"surface-now", "the CPU reads an IOSurface as soon as the drawing is scheduled", {}, [](Ctx &c) { surface_now(c, true); }},
        {"surface-webkit", "the same right after commit, as WebKit's GPU process (NativeMetal's own rule)", {}, [](Ctx &c) {
             setprogname("com.apple.WebKit.GPU");
             surface_now(c, c.dev.name && ![c.dev.name containsString:@"NativeMetal"]);
         }},
        {"mip-write-array", "two slices of a nonzero-base array view", {}, [](Ctx &c) { mip_slices(c, false); }},
        {"mip-write-3d", "first and last depth slices of four levels", {}, [](Ctx &c) { mip_slices(c, true); }},
        {"mip-write-indirect", "two writable argument-buffer textures, no direct slots", {}, [](Ctx &c) {
             mip_writes(c, 2, true, false, 2);
         }},
        {"mip-write-mixed", "indirect source, two indirect and six direct outputs", {}, [](Ctx &c) {
             mip_writes(c, 8, true, true, 2);
         }},
        {"mip-write-dynamic", "one texture, four LODs in one dispatch", {}, [](Ctx &c) { mip_writes(c, 1, false, false); }},
        {"mip-write-multi", "sparse LOD outputs and a stale binding with skip disabled",
         {{"NATIVE_METAL_DISABLE_BINDLESS_SKIP", "1"}}, [](Ctx &c) {
             for (unsigned n : {2u, 4u, 8u}) mip_writes(c, n, false, false);
         }},
        {"mip-write-switch", "reverse store order without rebinding, rotate views", {}, [](Ctx &c) {
             for (unsigned n : {2u, 4u, 8u}) mip_writes(c, n, true, false);
         }},
        {"mip-write-argbuf", "argument-buffer input with four direct LOD outputs", {}, [](Ctx &c) { mip_writes(c, 4, true, true); }},
        {"mips", "compute writes every mip level, a draw reads each", {kSysmem}, [](Ctx &c) {
             id<MTLTexture> t = c.texture(256, 256, MTLPixelFormatRGBA8Unorm, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 5);
             id<MTLCommandBuffer> cb = [c.queue commandBuffer];
             id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
             [e setComputePipelineState:c.compute(@"mip_cs")];
             for (uint32_t l = 0; l < 5; ++l) {
                 const float col[4] = {(l + 1) * 0.2f, 1 - l * 0.2f, 0.5f, 1};
                 [e setTexture:[t newTextureViewWithPixelFormat:t.pixelFormat textureType:MTLTextureType2D levels:NSMakeRange(l, 1) slices:NSMakeRange(0, 1)] atIndex:0];
                 [e setBytes:col length:sizeof(col) atIndex:0];
                 [e dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
             }
             [e endEncoding];
             c.run(cb, "mip writes");
             for (uint32_t l = 0; l < 5; ++l) {
                 id<MTLTexture> rt = c.texture(64, 64, MTLPixelFormatRGBA8Unorm, kRt);
                 const Quad q{{-1, 1, 1, -1}, {0, 0, 0, 1}, {0.5f, 0, 0, 0}};
                 const float lod = float(l);
                 id<MTLCommandBuffer> d = [c.queue commandBuffer];
                 id<MTLRenderCommandEncoder> r = [d renderCommandEncoderWithDescriptor:pass(rt, MTLLoadActionClear)];
                 [r setRenderPipelineState:c.render(@"lod_fs", MTLPixelFormatRGBA8Unorm)];
                 [r setVertexBytes:&q length:sizeof(q) atIndex:0];
                 [r setFragmentTexture:t atIndex:0];
                 [r setFragmentBytes:&lod length:4 atIndex:0];
                 [r drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                 [r endEncoding];
                 c.run(d, "mip read");
                 compare("mip level", c.read(rt), 64, 64, 1, [=](uint32_t, uint32_t, float f[4]) { f[0] = (l + 1) * 0.2f; f[1] = 1 - l * 0.2f; f[2] = 0.5f; f[3] = 1; });
             }
         }},
        {"depth-nolrz", "depth test, panel size, system memory, hardware LRZ off", {kSysmem, {"NATIVE_METAL_DISABLE_LRZ", "1"}},
         [](Ctx &c) { depth_pass(c, kPanelW, kPanelH); }},
        {"depth-lrz", "the same with LRZ on (two-slice image layout)", {kSysmem}, [](Ctx &c) { depth_pass(c, kPanelW, kPanelH); }},
        {"fetch-sysmem", "framebuffer fetch, 6 layers, system memory", {kSysmem}, [](Ctx &c) { fetch_pass(c, 1024, 768, 6); }},
        {"tile-one", "tile memory: a pass that fits one tile", {GMEM_ENV, {"NM_A840_VSC", "0"}}, [](Ctx &c) {
             id<MTLTexture> t = c.texture(256, 256, MTLPixelFormatRGBA8Unorm, kRt);
             draw_grid(c, t, 8, 5, MTLLoadActionClear);
             compare("grid", c.read(t), 256, 256, 1, grid_pixel(8, 256, 256));
         }},
        {"tile-many", "tile memory: panel size, many tiles, no visibility stream", {GMEM_ENV, {"NM_A840_VSC", "0"}}, [](Ctx &c) {
             id<MTLTexture> t = c.texture(kPanelW, kPanelH, MTLPixelFormatRGBA8Unorm, kRt);
             draw_grid(c, t, 24, 9, MTLLoadActionClear);
             compare("grid", c.read(t), kPanelW, kPanelH, 1, grid_pixel(24, kPanelW, kPanelH));
         }},
        {"tile-vsc", "the same with hardware visibility binning", {GMEM_ENV}, [](Ctx &c) {
             id<MTLTexture> t = c.texture(kPanelW, kPanelH, MTLPixelFormatRGBA8Unorm, kRt);
             draw_grid(c, t, 24, 9, MTLLoadActionClear);
             compare("grid", c.read(t), kPanelW, kPanelH, 1, grid_pixel(24, kPanelW, kPanelH));
         }},
        {"tile-depth", "tile memory with depth, binning and LRZ", {GMEM_ENV}, [](Ctx &c) { depth_pass(c, kPanelW, kPanelH); }},
        {"tile-fetch", "framebuffer fetch in tile memory, several tiles", {GMEM_ENV}, [](Ctx &c) { fetch_pass(c, 1280, 720, 8); }},
        {"tile-msaa", "4x antialiasing in tile memory (the most bytes a pixel, so the smallest tiles; it has no other path)", {GMEM_ENV, REAL_MSAA}, [](Ctx &c) { msaa_pass(c, 1280, 720); }},
        {"msaa-stencil", "4x with a stencil buffer, as apps set it up, every rule as shipped", {}, msaa_stencil},
        {"tile-stencil", "the same with four real samples", {GMEM_ENV, REAL_MSAA}, msaa_stencil},
        {"msaa-real", "four real samples, every other rule as shipped", {REAL_MSAA}, msaa_stencil},
        {"defaults", "every rule as shipped: grid, depth, fetch at panel size", {}, [](Ctx &c) {
             id<MTLTexture> t = c.texture(kPanelW, kPanelH, MTLPixelFormatRGBA8Unorm, kRt);
             draw_grid(c, t, 24, 9, MTLLoadActionClear);
             compare("grid", c.read(t), kPanelW, kPanelH, 1, grid_pixel(24, kPanelW, kPanelH));
             depth_pass(c, kPanelW, kPanelH);
             fetch_pass(c, kPanelW, kPanelH, 4);
         }},
        {"burst", "600 command buffers queued behind a slow one (fills the kernel's ring)", {}, [](Ctx &c) {
             const uint32_t n = 256, count = 600, slow = 4096;
             id<MTLCommandQueue> q = [c.dev newCommandQueueWithMaxCommandBufferCount:count + 8];
             id<MTLBuffer> v = c.buffer(n * 4, 0), s = c.buffer(slow * 4, 1);
             id<MTLComputePipelineState> inc = c.compute(@"inc_cs"), wait = c.compute(@"slow_cs");
             id<MTLCommandBuffer> last = nil;
             for (uint32_t i = 0; i <= count; ++i) {
                 @autoreleasepool {
                     id<MTLCommandBuffer> cb = [q commandBuffer];
                     id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                     [e setComputePipelineState:i == 0 ? wait : inc];
                     [e setBuffer:i == 0 ? s : v offset:0 atIndex:0];
                     [e dispatchThreads:MTLSizeMake(i == 0 ? slow : n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                     [e endEncoding];
                     if (i == count) last = cb;
                     else [cb commit];
                 }
             }
             printf("  %.2f ms after the last commit\n", c.run(last, "burst"));
             for (uint32_t i = 0; i < n; ++i)
                 if (((uint32_t *)v.contents)[i] != count) wrong([NSString stringWithFormat:@"counter %u is %u, want %u", i, ((uint32_t *)v.contents)[i], count]);
         }},
        {"blur-loop", "240 panel-size blur frames, two passes each (timing)", {}, [](Ctx &c) {
             const MTLTextureUsage u = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
             id<MTLTexture> a = c.texture(kPanelW, kPanelH, MTLPixelFormatRGBA8Unorm, u), b = c.texture(kPanelW, kPanelH, MTLPixelFormatRGBA8Unorm, u);
             id<MTLCommandBuffer> k = [c.queue commandBuffer];
             [[k renderCommandEncoderWithDescriptor:pass(a, MTLLoadActionClear, MTLClearColorMake(0.25, 0.5, 0.75, 1))] endEncoding];
             c.run(k, "clear");
             id<MTLComputePipelineState> p = c.compute(@"blur_cs");
             std::vector<double> ms;
             for (int f = 0; f < 240; ++f) {
                 @autoreleasepool {
                     id<MTLCommandBuffer> cb = [c.queue commandBuffer];
                     for (int d = 0; d < 2; ++d) {
                         const int dir[2] = {d == 0, d == 1};
                         id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                         [e setComputePipelineState:p];
                         [e setTexture:d ? b : a atIndex:0];
                         [e setTexture:d ? a : b atIndex:1];
                         [e setBytes:dir length:sizeof(dir) atIndex:0];
                         [e dispatchThreads:MTLSizeMake(kPanelW, kPanelH, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                         [e endEncoding];
                     }
                     ms.push_back(c.run(cb, "blur frame"));
                 }
             }
             std::sort(ms.begin(), ms.end());
             printf("  frame p50 %.2f ms, p95 %.2f ms, worst %.2f ms\n", ms[120], ms[228], ms[239]);
             compare("flat colour survives", c.read(a), kPanelW, kPanelH, 2, [](uint32_t, uint32_t, float f[4]) { f[0] = 0.25f; f[1] = 0.5f; f[2] = 0.75f; f[3] = 1; });
         }},
    };
}

} // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string bundle, step;
    bool system = false, list = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bundle" && i + 1 < argc) bundle = argv[++i];
        else if (a == "--step" && i + 1 < argc) step = argv[++i];
        else if (a == "--system") system = true;
        else if (a == "--list") list = true;
        else { fprintf(stderr, "usage: %s --list | (--bundle PATH | --system) --step NAME\n", argv[0]); return 2; }
    }
    const std::vector<Step> all = steps();
    if (list) {
        for (const Step &s : all) printf("%s\t%s\n", s.name, s.what);
        return 0;
    }
    if (system == !bundle.empty()) { fprintf(stderr, "give --bundle PATH or --system\n"); return 2; }
    for (const Step &s : all) {
        if (step != s.name) continue;
        for (const auto &kv : s.env) setenv(kv.first, kv.second, 1);
        @autoreleasepool {
            Ctx c{};
            c.open(bundle);
            s.body(c);
        }
        printf("%s %s\n", g_check ? "PASS" : "REHEARSED (results not compared)", s.name);
        fflush(stdout);
        _exit(0);
    }
    fprintf(stderr, "no step %s\n", step.c_str());
    return 2;
}
