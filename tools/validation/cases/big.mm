// SPDX-License-Identifier: MIT
// clang++ -isysroot "$(xcrun --show-sdk-path)" -arch arm64e -O2 -std=c++17 -fobjc-arc -framework Foundation
// -framework Metal big.mm -o big && codesign -f -s - --pagesize 4096 big
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

using U = uint32_t;
using B = id<MTLBuffer>;
using T = id<MTLTexture>;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static int errors;

static NSString *src = @R"MSL(
#include <metal_stdlib>
using namespace metal;
// Only lane zero writes; address by the raw group ID, NOT by the value under test.
kernel void grid(device uint2 *o [[buffer(0)]], uint3 i [[thread_position_in_grid]],
                 uint3 g [[threadgroup_position_in_grid]], uint3 l [[thread_position_in_threadgroup]]) {
    if (any(l != uint3(0))) return;
    uint k = g.x + g.y + g.z;
    o[k] = uint2(i.x + i.y + i.z, uint(k >= 65536u));
}
inline uint4 pattern(uint i) {
    return (i + 1171u) * uint4(2654435761u,2246822519u,3266489917u,668265263u);
}
kernel void arithmetic(device uint4 *o [[buffer(0)]], constant uint &base [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) { o[i] = pattern(base+i); }
kernel void bufWrite(device uint4 *b [[buffer(0)]], device const uint *ix [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) { b[ix[i]] = pattern(i); }
kernel void bufRead(device const uint4 *b [[buffer(0)]], device const uint *ix [[buffer(1)]],
                    device uint4 *o [[buffer(2)]], uint i [[thread_position_in_grid]]) { o[i] = b[ix[i]]; }
kernel void texWrite(texture2d<uint,access::write> t [[texture(0)]], device const uint *ix [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    uint k=ix[i]; t.write(pattern(i),uint2(k&4095u,k>>12));
}
kernel void texRead(texture2d<uint,access::read> t [[texture(0)]], device const uint *ix [[buffer(1)]],
                    device uint4 *o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint k=ix[i]; o[i]=t.read(uint2(k&4095u,k>>12));
}
)MSL";

static void require(bool ok, NSString *why) {
    if (!ok)
        @throw [NSException exceptionWithName:@"big" reason:why userInfo:nil];
}
static B buf(U n) {
    B b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    require(b != nil, @"buffer allocation failed");
    return b;
}
template <class F> static void run(NSString *name, F encode) {
    @autoreleasepool {
        NSError *err = nil;
        auto pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
        require(pipe != nil, err.description ?: @"pipeline");
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        encode(e);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted, cb.error.description ?: @"command");
    }
}
template <class F> static void test(const char *label, F f) {
    @autoreleasepool {
        @try {
            bool ok = f();
            printf("%s %s\n", ok ? "PASS" : "FAIL", label);
            errors += !ok;
        } @catch (NSException *e) {
            printf("FAIL %s: %s\n", label, e.reason.UTF8String);
            ++errors;
        }
        fflush(stdout);
    }
}
static bool grid(U dim, U groups, U width, bool partial) {
    B dst = buf(groups * 8);
    memset(dst.contents, 0xcd, dst.length);
    auto axis = [=](U n) { return MTLSizeMake(dim == 0 ? n : 1, dim == 1 ? n : 1, dim == 2 ? n : 1); };
    run(@"grid", [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:dst offset:0 atIndex:0];
        if (partial)
            [e dispatchThreads:axis((groups - 1) * width + 1) threadsPerThreadgroup:axis(width)];
        else
            [e dispatchThreadgroups:axis(groups) threadsPerThreadgroup:axis(width)];
    });
    auto p = (const U *)dst.contents;
    U bad = 0;
    for (U g = 0; g < groups; g++) {
        if (p[2 * g] == g * width && p[2 * g + 1] == U(g >= 65536u))
            continue;
        if (!bad++)
            printf("  first group=%u got id=%u high=%u expected id=%u high=%u\n", g, p[2 * g], p[2 * g + 1],
                   g * width, U(g >= 65536u));
    }
    if (bad)
        printf("  bad groups=%u/%u\n", bad, groups);
    return !bad;
}

static constexpr U K = 1u << 24;
static constexpr U ix[] = {0, 1, 4095, 4096, K / 2 - 1, K / 2, K - 2, K - 1, K, K + 1, K + 2048, K + 4095};
static constexpr U N = sizeof(ix) / sizeof(U);
static bool check(const U *p, U base, bool sparse = false) {
    constexpr U f[] = {2654435761u, 2246822519u, 3266489917u, 668265263u};
    for (U i = 0; i < N; i++)
        for (U c = 0; c < 4; c++) {
            U got = p[4 * (sparse ? ix[i] : i) + c], want = (base + i + 1171u) * f[c];
            if (got != want) {
                printf("  i=%u element=%u lane=%u got=%08x want=%08x\n", i, ix[i], c, got, want);
                return false;
            }
        }
    return true;
}
static bool resource(bool tex) {
    B loc = buf(sizeof(ix)), dst = buf(N * 16), b = nil;
    T t = nil;
    memcpy(loc.contents, ix, sizeof(ix));
    memset(dst.contents, 0xcd, dst.length);
    if (tex) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                                    width:4096
                                                                   height:4097
                                                                mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        t = [dev newTextureWithDescriptor:d];
        require(t != nil, @"texture allocation failed");
    } else
        b = buf((K + 4096) * 16);
    auto dispatch = [&](bool write) {
        run(tex ? (write ? @"texWrite" : @"texRead") : (write ? @"bufWrite" : @"bufRead"),
            [&](id<MTLComputeCommandEncoder> e) {
                if (tex)
                    [e setTexture:t atIndex:0];
                else
                    [e setBuffer:b offset:0 atIndex:0];
                [e setBuffer:loc offset:0 atIndex:1];
                if (!write)
                    [e setBuffer:dst offset:0 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(N, 1, 1)];
            });
    };
    dispatch(true);
    bool ok = tex || check((const U *)b.contents, 0, true);
    dispatch(false);
    return check((const U *)dst.contents, 0) && ok;
}
int main() {
    @autoreleasepool {
        auto start = std::chrono::steady_clock::now();
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib || !queue) {
            fprintf(stderr, "FAIL init: %s\n", err.description.UTF8String);
            return 2;
        }
        printf("device: %s\n", dev.name.UTF8String);
        test("arithmetic crossing 2^24 with 12 lanes", [] {
            B dst = buf(16 * N);
            U base = K - 6;
            run(@"arithmetic", [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:dst offset:0 atIndex:0];
                [e setBytes:&base length:4 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(N, 1, 1)];
            });
            return check((const U *)dst.contents, base);
        });
        test("x 65536 x 128 (last group fits)", [] { return grid(0, 65536, 128, false); });
        test("x 65537 x 128 (first high group)", [] { return grid(0, 65537, 128, false); });
        test("x 65537 x 128 partial dispatchThreads", [] { return grid(0, 65537, 128, true); });
        test("x 131072 x 128 (2^24 threads)", [] { return grid(0, 131072, 128, false); });
        test("x 65536 x 256 (2^24 threads)", [] { return grid(0, 65536, 256, false); });
        test("x 65537 x 1", [] { return grid(0, 65537, 1, false); });
        test("y 65537 x 1", [] { return grid(1, 65537, 1, false); });
        test("z 65537 x 1", [] { return grid(2, 65537, 1, false); });
        test("buffer 256 MiB + 64 KiB, 12 lanes", [] { return resource(false); });
        test("texture 4096 x 4097 RGBA32Uint, 12 lanes", [] { return resource(true); });
        printf("%d failures, %.3f s\n", errors,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return errors ? 1 : 0;
    }
}
