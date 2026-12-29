// SPDX-License-Identifier: BSD-2-Clause-Patent
// Run both NM_A829_TILED_BC=0 and 1 with NATIVE_METAL_LOG_TEX_LAYOUT=1.
// The independent control (allowGPUOptimizedContents=false) must stay linear.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
uint packColor(float4 c) {
    uint4 v = uint4(c * 255.f + 0.5f);
    return v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
}
kernel void inspect(texture2d<float> image [[texture(0)]], device uint *out [[buffer(0)]],
                    constant uint2 &size [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= size.x || p.y >= size.x) return;
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest, mip_filter::nearest);
    float2 uv = (float2(p) + 0.5f) / float(size.x);
    out[p.y * size.x + p.x] = packColor(image.sample(s, uv, level(float(size.y))));
}
kernel void materials(texture2d<float> base [[texture(0)]], texture2d<float> normal [[texture(1)]],
                      texture2d<float> mask [[texture(2)]], device uint *out [[buffer(0)]],
                      constant uint2 &size [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    float2 uv = (float2(p) + 0.5f) / float(size.x);
    if (size.y) uv = float2(0.25f * uv.x - uv.y, uv.x + 0.25f * uv.y);
    float4 albedo = base.sample(s, uv, level(0.7f));
    float2 n = normal.sample(s, uv, level(0.7f)).xy;
    float m = mask.sample(s, uv, level(0.7f)).x;
    out[p.y * size.x + p.x] = packColor(albedo * 0.5f + float4(n, m, 1.f) * 0.5f);
}
)";

using Clock = std::chrono::steady_clock;
using Texture = id<MTLTexture>;
using Textures = std::array<Texture, 3>;
constexpr unsigned W = 2048, levels = 12;
constexpr MTLPixelFormat rgba = MTLPixelFormatBC7_RGBAUnorm_sRGB;
constexpr MTLPixelFormat normalFormat = MTLPixelFormatBC5_RGUnorm;
constexpr MTLPixelFormat mask = MTLPixelFormatBC4_RUnorm;

// Valid blocks with one independently varying colour per 4x4 square.
// BC7 mode 6 uses two identical 7-bit RGBA endpoints, zero p-bits and indices.
// BC4 and BC5 use endpoint zero for every index.
static uint32_t block(MTLPixelFormat fmt, uint32_t code, uint8_t *p) {
    uint32_t color = (code * 2654435761u + 0xc4771aa9u) & 0xfefefefeu;
    if (fmt == rgba) {
        uint64_t bits = 1u << 6;
        static const auto srgb = [] {
            std::array<unsigned, 256> t{};
            for (unsigned i = 0; i < 256; ++i) {
                double x = double(i) / 255.;
                t[i] = std::lround(255. * (x <= .04045 ? x / 12.92 : std::pow((x + .055) / 1.055, 2.4)));
            }
            return t;
        }();
        uint32_t expected = color & 0xff000000;
        for (unsigned c = 0; c < 4; ++c) {
            unsigned v = (color >> (8 * c)) & 255;
            bits |= uint64_t((v >> 1) * 129) << (7 + 14 * c);
            if (c != 3) expected |= srgb[v] << (8 * c);
        }
        std::memcpy(p, &bits, 8);
        return expected;
    }
    p[0] = color & 255;
    if (fmt == normalFormat) p[8] = (color >> 8) & 255;
    return 0xff000000 | (color & (fmt == normalFormat ? 0xffff : 0xff));
}

static double run(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso, id<MTLBuffer> out,
                  const Textures &textures, unsigned w, unsigned arg, unsigned batch) {
    @autoreleasepool {
        auto cb = [q commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        for (unsigned i = 0; i < 3; ++i)
            if (textures[i]) [e setTexture:textures[i] atIndex:i];
        [e setBuffer:out offset:0 atIndex:0];
        unsigned args[] = {w, arg};
        [e setBytes:args length:sizeof(args) atIndex:1];
        for (unsigned i = 0; i < batch; ++i)
            [e dispatchThreadgroups:MTLSizeMake((w+15)/16,(w+15)/16,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"command failed: %@", cb.error);
            std::exit(2);
        }
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / batch;
    }
}

static bool check(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso, id<MTLBuffer> out,
                  Texture target, Texture linear, MTLPixelFormat fmt) {
    const unsigned cpp = fmt == mask ? 8 : 16;
    std::array<std::vector<uint8_t>, levels> input;
    std::array<std::vector<uint32_t>, levels> expected;
    double upload = 0;
    for (unsigned m = 0; m < levels; ++m) {
        const unsigned w = W >> m, n = (w + 3) / 4, stride = (n + 1) * cpp;
        input[m].resize(n * stride);
        expected[m].resize(n * n);
        for (unsigned j = 0; j < n; ++j)
            for (unsigned i = 0; i < n; ++i)
                expected[m][j*n+i] = block(fmt, m * 365479u + j*n + i, input[m].data() + j*stride + i*cpp);
        auto region = MTLRegionMake2D(0,0,w,w);
        [linear replaceRegion:region mipmapLevel:m withBytes:input[m].data() bytesPerRow:stride];
        auto start = Clock::now();
        [target replaceRegion:region mipmapLevel:m withBytes:input[m].data() bytesPerRow:stride];
        upload += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    // Check all levels after the last upload to catch any overlap.
    unsigned total = 0;
    for (unsigned m = 0; m < levels; ++m) {
        const unsigned w = W >> m, n = (w + 3) / 4, stride = (n + 1) * cpp;
        std::vector<uint8_t> data(n * stride, 0x5c);
        [target getBytes:data.data() bytesPerRow:stride fromRegion:MTLRegionMake2D(0,0,w,w) mipmapLevel:m];
        for (unsigned j = 0; j < n; ++j)
            std::memset(input[m].data() + j*stride + n*cpp, 0x5c, cpp);
        if (data != input[m]) {
            fprintf(stderr, "FAIL bytes fmt=%lu m=%u index=%td\n", (unsigned long)fmt, m,
                    std::mismatch(data.begin(), data.end(), input[m].begin()).first - data.begin());
            return false;
        }
        std::memset(out.contents, 0x5a, (w*w+1)*4);
        run(q, pso, out, {linear}, w, m, 1);
        auto ptr = (const uint32_t *)out.contents;
        std::vector<uint32_t> ref(ptr, ptr + w*w);
        std::memset(out.contents, 0xa5, (w*w+1)*4);
        run(q, pso, out, {target}, w, m, 1);
        auto got = (const uint32_t *)out.contents;
        if (got[w*w] != 0xa5a5a5a5) return false;
        for (unsigned k = 0; k < w*w; ++k) {
            const uint32_t cpu = expected[m][(k/w/4)*n + (k%w)/4];
            bool ok = ref[k] == got[k];
            for (unsigned c = 0; c < 4; ++c) {
                int diff = int((cpu >> (8*c)) & 255) - int((got[k] >> (8*c)) & 255);
                ok &= std::abs(diff) <= (fmt == rgba && c < 3 ? 1 : 0);
            }
            if (!ok) {
                fprintf(stderr, "FAIL sample fmt=%lu m=%u i=%u cpu=%08x lin=%08x got=%08x\n",
                        (unsigned long)fmt, m, k, cpu, ref[k], got[k]);
                return false;
            }
        }
        total += w*w;
    }
    printf("PASS fmt=%lu levels=%u texels=%u upload_us=%.3f\n", (unsigned long)fmt, levels, total, upload);
    return true;
}

// Changing only the transfer function of a texture view does not change
// its storage. Exercise rebased views right down to the 1x1 mip.
static bool checkViews(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                       id<MTLBuffer> out, MTLPixelFormat fmt) {
    constexpr unsigned width = 1024, count = 11;
    const bool bc = fmt == rgba;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:width height:width mipmapped:YES];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    d.allowGPUOptimizedContents = YES;
    auto target = [dev newTextureWithDescriptor:d];
    d.allowGPUOptimizedContents = NO;
    auto linear = [dev newTextureWithDescriptor:d];
    if (!target || !linear) return false;
    unsigned total = 0;
    for (unsigned m = 0; m < count; ++m) {
        const unsigned w = width >> m, n = bc ? (w + 3) / 4 : w;
        const unsigned stride = n * (bc ? 16 : 4);
        std::vector<uint8_t> data(n * stride);
        for (unsigned i = 0; i < n*n; ++i) {
            if (bc) block(fmt, i + m*365479u, data.data() + 16*i);
            else {
                uint32_t c = (i + m*365479u) * 2654435761u + 0xc4771aa9u;
                std::memcpy(data.data() + 4*i, &c, 4);
            }
        }
        auto region = MTLRegionMake2D(0,0,w,w);
        [target replaceRegion:region mipmapLevel:m withBytes:data.data() bytesPerRow:stride];
        [linear replaceRegion:region mipmapLevel:m withBytes:data.data() bytesPerRow:stride];
        auto view = [&](Texture t) {
            return [t newTextureViewWithPixelFormat:bc ? MTLPixelFormatBC7_RGBAUnorm : MTLPixelFormatRGBA8Unorm_sRGB
                                        textureType:MTLTextureType2D levels:NSMakeRange(m, count - m)
                                             slices:NSMakeRange(0,1)];
        };
        auto lv = view(linear), tv = view(target);
        if (!lv || !tv) return false;
        std::memset(out.contents, 0x5a, w*w*4);
        run(q, pso, out, {lv}, w, 0, 1);
        auto ptr = (const uint32_t *)out.contents;
        std::vector<uint32_t> ref(ptr, ptr + w*w);
        std::memset(out.contents, 0xa5, w*w*4);
        run(q, pso, out, {tv}, w, 0, 1);
        auto got = (const uint32_t *)out.contents;
        for (unsigned i = 0; i < w*w; ++i) {
            unsigned blockNo = bc ? ((i/w)/4)*n + (i%w)/4 : i;
            uint32_t c = (blockNo + m*365479u) * 2654435761u + 0xc4771aa9u;
            if (ref[i] != got[i] || (bc ? got[i] != (c & 0xfefefefeu) : (got[i] >> 24) != (c >> 24))) {
                fprintf(stderr, "FAIL view fmt=%lu m=%u i=%u raw=%08x lin=%08x got=%08x\n",
                        (unsigned long)fmt, m, i, c, ref[i], got[i]);
                return false;
            }
        }
        total += w*w;
    }
    printf("PASS views fmt=%lu levels=%u texels=%u\n", (unsigned long)fmt, count, total);
    return true;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        auto inspect = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inspect"] error:&err];
        auto materials = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"materials"] error:&err];
        auto out = [dev newBufferWithLength:(W*W+1)*4 options:MTLResourceStorageModeShared];
        if (!q || !inspect || !materials || !out) { NSLog(@"setup failed: %@", err); return 1; }
        if (argc == 2 && !std::strcmp(argv[1], "--views"))
            return checkViews(dev, q, inspect, out, MTLPixelFormatRGBA8Unorm) &&
                   checkViews(dev, q, inspect, out, rgba) ? 0 : 5;
        Textures target{}, linear{};
        unsigned i = 0;
        for (auto fmt : {rgba, normalFormat, mask}) {
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:W mipmapped:YES];
            d.storageMode = MTLStorageModeShared;
            d.usage = MTLTextureUsageShaderRead;
            d.allowGPUOptimizedContents = YES;
            target[i] = [dev newTextureWithDescriptor:d];
            d.allowGPUOptimizedContents = NO;
            linear[i] = [dev newTextureWithDescriptor:d];
            if (!target[i] || !linear[i] || !check(q, inspect, out, target[i], linear[i], fmt)) return 3;
            ++i;
        }
        constexpr unsigned width = 1024;
        for (unsigned mode = 0; mode < 2; ++mode) {
            run(q, materials, out, linear, width, mode, 1);
            auto ptr = (const uint32_t *)out.contents;
            std::vector<uint32_t> ref(ptr, ptr + width*width);
            // Thirty-two short dispatches can finish before GPU/DDR boost.
            // Accumulate command-buffer time for this mode, not host wall time.
            constexpr unsigned batch = 8, samples = 63;
            double warm = 0;
            while (warm < 120000.) {
                double us = run(q, materials, out, target, width, mode, batch);
                if (!(us > 0)) return 4;
                warm += us * batch;
            }
            std::array<double, samples> times{};
            for (auto &us : times) {
                std::memset(out.contents, 0x5a, width*width*4);
                us = run(q, materials, out, target, width, mode, batch);
                if (!(us > 0) || std::memcmp(out.contents, ref.data(), width*width*4)) {
                    fprintf(stderr, "FAIL trilinear mode=%u\n", mode);
                    return 4;
                }
            }
            std::sort(times.begin(), times.end());
            printf("PASS trilinear_%s median_us=%.3f p10_us=%.3f p90_us=%.3f warmup_ms=%.3f samples=%u batch=%u\n",
                   mode ? "oblique" : "straight", times[samples/2], times[6], times[56], warm / 1000., samples, batch);
        }
    }
}
