// SPDX-License-Identifier: BSD-2-Clause-Patent
// ABBA probe for NM_AIR_LOOP_SAMPLE. Each layer has one independent channel:
// the CPU can verify all three contributions without emulating a sampler.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Params { uint n; float3 limits; float4 taps[3]; float3 weights; float step; };
kernel void probe(constant Params &p [[buffer(0)]],
                  texture2d_array<float> src [[texture(0)]],
                  texture2d<float,access::write> dst [[texture(1)]],
                  uint2 xy [[thread_position_in_grid]]) {
  float t = 0.02f + float(xy.x & 7u) * 0.00025f;
  float3 accum = float3(0.0f);
  float3 atten = float3(1.f);
  float4 tap = float4(0.0f);
  float2 rates = float2(0.0f);
  int prev = -1;
  float2 uv = float2(xy) / 128.f;
  float4 a = p.taps[0] + float4(uv.xy, uv.xy);
  float4 b = p.taps[1] + float4(uv.yx, uv.yx);
  float4 e = p.taps[2] + float4(uv.xy, uv.yx);
  for (uint i = 0; i < p.n; ++i) {
    float z = (t * 3.1f + 0.01f) / (t + 1.0f);
    float level = float(z >= p.limits.x) + float(z >= p.limits.y) + float(z >= p.limits.z);
    int k = min(int(level), 2);
    if (k != prev) {
      tap = k == 0 ? a : k == 1 ? b : e;
      rates = k == 0 ? b.zw : k == 1 ? e.xy : a.zw;
      prev = k;
    }
    float2 pos = tap.xy + t*tap.zw + rates * p.step;
    float fk = float(k);
    uint layer = uint(trunc(fk + copysign(as_type<float>(0x3effffffu),fk)));
    float c = exp2(-0.5f * max(t * 1.1f - 0.4f, 0.f)) * t;
    float d = c * 1.442695f;
    atten *= exp2(-p.weights * d);
    constexpr sampler smp(coord::normalized,address::clamp_to_edge,filter::nearest);
    accum += src.sample(smp,pos,layer,metal::level(0)).xyz * (atten * c);
    t *= p.step;
  }
  dst.write(float4(accum, 1.0), xy);
}
)";

struct alignas(16) Params {
    uint32_t n;
    simd_float3 limits;
    simd_float4 taps[3];
    simd_float3 weights;
    float step;
};

static simd_float4 expected(const Params &p, unsigned x) {
    float t = 0.02f + float(x & 7) * 0.00025f;
    simd_float4 out = {0, 0, 0, 1};
    simd_float3 attenuation = {1, 1, 1};
    for (unsigned i = 0; i < p.n; ++i) {
        const float z = (t * 3.1f + 0.01f) / (t + 1.f);
        const int k = std::min(2, (z >= p.limits.x) + (z >= p.limits.y) + (z >= p.limits.z));
        const float c = std::exp2(-0.5f * std::max(t * 1.1f - 0.4f, 0.f)) * t;
        const float d = c * 1.442695f;
        for (int j = 0; j < 3; ++j) attenuation[j] *= std::exp2(-p.weights[j] * d);
        out[k] += attenuation[k] * c;
        t *= p.step;
    }
    return out;
}

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&error];
        if (!lib || !queue) { NSLog(@"Metal: %@", error); return 1; }
        auto fn = [lib newFunctionWithName:@"probe"];
        auto pipe = [dev newComputePipelineStateWithFunction:fn error:&error];
        if (!pipe) { NSLog(@"Pipeline: %@", error); return 2; }
        constexpr unsigned W = 128, H = 128;
        auto region = MTLRegionMake2D(0, 0, W, H);
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                     width:W height:H mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderWrite;
        auto dst = [dev newTextureWithDescriptor:desc];
        desc.textureType = MTLTextureType2DArray;
        desc.arrayLength = 3;
        desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.usage = MTLTextureUsageShaderRead;
        auto src = [dev newTextureWithDescriptor:desc];
        if (!src || !dst) return 3;
        for (int layer = 0; layer < 3; ++layer) {
            std::vector<uint32_t> px(W * H, 255u << (8 * layer));
            [src replaceRegion:region mipmapLevel:0 slice:layer withBytes:px.data()
                   bytesPerRow:W * 4 bytesPerImage:W * H * 4];
        }
        Params p{};
        p.limits = {0.35f, 0.93f, 1.55f};
        p.weights = {0.05f, 0.11f, 0.2f};
        p.step = 1.09375f;
        for (int i = 0; i < 3; ++i) p.taps[i] = {i * 0.125f, 0.25f, 0.25f, i * 0.03125f};
        std::vector<simd_float4> got(W * H);
        for (unsigned n : {0u, 1u, 48u}) {
            p.n = n;
            std::vector<double> times;
            // A single dispatch can finish before the GPU has left its idle frequency.
            constexpr unsigned samples = 81;
            const unsigned repeats = n > 1 ? 8 : 1;
            const auto start = [NSProcessInfo processInfo].systemUptime;
            do {
                @autoreleasepool {
                    auto cb = [queue commandBuffer];
                    auto e = [cb computeCommandEncoder];
                    [e setComputePipelineState:pipe];
                    [e setBytes:&p length:sizeof(p) atIndex:0];
                    [e setTexture:src atIndex:0];
                    [e setTexture:dst atIndex:1];
                    for (unsigned r = 0; r < repeats; ++r)
                        [e dispatchThreadgroups:MTLSizeMake(W / 8, H / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"Dispatch: %@", cb.error); return 4; }
                    if (n > 1 && [NSProcessInfo processInfo].systemUptime - start > 1.2)
                        times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats);
                }
            } while (n > 1 && times.size() < samples);
            [dst getBytes:got.data() bytesPerRow:W * sizeof(simd_float4) fromRegion:region mipmapLevel:0];
            simd_float4 refs[8];
            for (unsigned i = 0; i < 8; ++i) refs[i] = expected(p, i);
            float worst = 0;
            for (unsigned i = 0; i < W * H; ++i) {
                for (unsigned j = 0; j < 4; ++j) {
                    const float ref = refs[i & 7][j], v = got[i][j];
                    const float err = std::abs(v - ref) / std::max(1.f, ref);
                    if (!(err < 2e-4f) || v != got[i & 7][j]) {
                        fprintf(stderr, "FAIL trips=%u pixel=%u channel=%u got=%a want=%a\n", n, i, j, v, ref);
                        return 5;
                    }
                    worst = std::max(worst, err);
                }
            }
            printf("PASS trips=%u pixels=%u max_error=%.3g", n, W * H, worst);
            if (!times.empty()) {
                std::sort(times.begin(), times.end());
                if (times.front() <= 0) return 6;
                printf(" median_us=%.2f p10_us=%.2f p90_us=%.2f\n",
                       times[samples / 2], times[samples / 10], times[samples * 9 / 10]);
                for (int i = 0; i < 8; ++i)
                    printf(" (%a,%a,%a)", got[i].x, got[i].y, got[i].z);
            }
            puts("");
        }
    }
}
