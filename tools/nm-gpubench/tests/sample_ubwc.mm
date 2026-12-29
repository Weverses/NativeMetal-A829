// SPDX-License-Identifier: BSD-2-Clause-Patent
// Build with -include tools/validation/driver.h for an isolated driver. Run in
// separate processes with NM_A829_SAMPLE_UBWC=0 and 1, NM_GPU_TIMESTAMPS=1 and
// NATIVE_METAL_LOG_TEX_LAYOUT=1. The noopt control must remain st_lin.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void sample_lut(texture2d<float> tex [[texture(0)]],
                       device uint *out [[buffer(0)]],
                       uint2 g [[thread_position_in_grid]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    uint2 size(tex.get_width(), tex.get_height());
    uint acc = 0;
    for (uint i = 0; i < 4; ++i) {
        uint2 p = (g + uint2(i * 37, i * 113)) & (size - 1);
        float4 c = tex.sample(s, (float2(p) + 0.5f) / float2(size), level(0.0f));
        uint4 b = uint4(c * 255.f + 0.5f);
        acc = acc * 33u + (b.x | (b.y << 8) | (b.z << 16) | (b.w << 24));
    }
    out[g.y * size.x + g.x] = acc;
}
)";

using Clock = std::chrono::steady_clock;
static double usSince(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

static bool check(const char *stage, const std::vector<uint32_t>& ref, const uint32_t *got) {
    auto diff = std::mismatch(ref.begin(), ref.end(), got);
    if (diff.first == ref.end()) return true;
    std::fprintf(stderr, "FAIL %s index=%td expected=%08x got=%08x\n", stage,
                 diff.first - ref.begin(), *diff.first, *diff.second);
    return false;
}

static bool run(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                unsigned w, unsigned h, bool noise, bool optimize) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                              width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    d.allowGPUOptimizedContents = optimize;
    auto tex = [dev newTextureWithDescriptor:d];
    auto out = [dev newBufferWithLength:(w * h + 1) * 4 options:MTLResourceStorageModeShared];
    if (!tex || !out || tex.buffer || tex.heap || tex.iosurface || tex.storageMode != MTLStorageModeShared)
        return false;

    unsigned state = 60;
    std::vector<uint32_t> input(w * h), readback(w * h);
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) {
            state = state * 1664525u + 1013904223u;
            input[y * w + x] = noise ? state : 0xff006633u + (x >> 3) + ((y >> 2) << 16);
        }
    auto whole = MTLRegionMake2D(0, 0, w, h);
    std::vector<double> uploads;
    for (int i = 0; i < 4; ++i) {
        auto start = Clock::now();
        [tex replaceRegion:whole mipmapLevel:0 withBytes:input.data() bytesPerRow:w * 4];
        if (i) uploads.push_back(usSince(start));
    }
    std::sort(uploads.begin(), uploads.end());
    // Cross compression blocks in both directions with an unaligned offset and padded rows.
    constexpr unsigned pw = 23, ph = 19, pitch = 27;
    auto sub = MTLRegionMake2D(3, 11, pw, ph);
    std::vector<uint32_t> patch(pitch * ph, 0xa5a5a5a5);
    for (unsigned y = 0; y < ph; ++y)
        for (unsigned x = 0; x < pw; ++x)
            input[(y + 11) * w + x + 3] = patch[y * pitch + x] = (x + 1) * (y + 37) * 919379u;
    auto begin = Clock::now();
    [tex replaceRegion:sub mipmapLevel:0 withBytes:patch.data() bytesPerRow:pitch * 4];
    double patchUs = usSince(begin);
    std::vector<uint32_t> expected(w * h + 1, 0);
    expected.back() = 0xa5a5a5a5;
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x)
            for (unsigned i = 0; i < 4; ++i) {
                auto& v = expected[y * w + x];
                v = v * 33u + input[((y + i * 113) & (h - 1)) * w + ((x + i * 37) & (w - 1))];
            }

    std::vector<double> times;
    constexpr unsigned batch = 4;
    for (unsigned i = 0; i <= 7; ++i) @autoreleasepool {
        std::memset(out.contents, 0xa5, out.length);
        auto cb = [q commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setTexture:tex atIndex:0];
        [e setBuffer:out offset:0 atIndex:0];
        for (unsigned n = 0; n < batch; ++n)
            [e dispatchThreadgroups:MTLSizeMake(w/16, h/16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"dispatch failed: %@", cb.error);
            return false;
        }
        if (!check("sample", expected, static_cast<const uint32_t *>(out.contents))) return false;
        double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / batch;
        if (!(us > 0)) return false;
        if (i) times.push_back(us);
    }
    std::sort(times.begin(), times.end());
    begin = Clock::now();
    [tex getBytes:readback.data() bytesPerRow:w * 4 fromRegion:whole mipmapLevel:0];
    double readUs = usSince(begin);
    if (!check("full", input, readback.data())) return false;
    std::vector<uint32_t> subRead(pitch * ph, 0xa5a5a5a5);
    [tex getBytes:subRead.data() bytesPerRow:pitch * 4 fromRegion:sub mipmapLevel:0];
    if (!check("subrect", patch, subRead.data())) return false;
    std::printf("PASS %s_%ux%u median_us=%.3f upload_us=%.3f patch_us=%.3f read_us=%.3f\n",
                !optimize ? "noopt" : noise ? "noise" : "ramp", w, h, times[3], uploads[1], patchUs, readUs);
    return true;
}

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        auto pso = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sample_lut"]
                                                           error:&err] : nil;
        if (!pso || !q) { NSLog(@"setup failed: %@", err); return 1; }
        if (!run(dev, q, pso, 512, 256, false, true) || !run(dev, q, pso, 1024, 1024, true, true) ||
            !run(dev, q, pso, 1024, 1024, false, true) || !run(dev, q, pso, 1024, 1024, false, false))
            return 2;
    }
}
