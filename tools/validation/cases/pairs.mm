// SPDX-License-Identifier: MIT
// Odd pairs and lane order, plus FP32 1x1/3x3 graphs vs exact CPU sums.
// Run with and without NM_CS_PAIR32=0; timings are for the graphs only.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#import <uuid/uuid.h>
#include <vector>

static NSString *shader = @R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void inspect_ids(device uint4 *out [[buffer(0)]], constant uint4 &extent [[buffer(1)]],
                        uint3 p [[thread_position_in_grid]], uint3 n [[threads_per_grid]],
                        uint3 l [[thread_position_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                        uint3 s [[threads_per_threadgroup]], uint3 c [[threadgroups_per_grid]],
                        uint i [[thread_index_in_threadgroup]]) {
    if(any(p>=extent.xyz)) return;
    uint k=4*(p.x+extent.x*(p.y+extent.y*p.z));
    out[k]=uint4(p,i);
    out[k+1]=uint4(l,n.x);
    out[k+2]=uint4(g,n.y);
    out[k+3]=uint4(s.x|(s.y<<10)|(s.z<<20), c.x|(c.y<<10)|(c.z<<20), n.z, extent.w);
}
kernel void shift4(device uint4 *out [[buffer(0)]], uint2 p [[thread_position_in_grid]],
                   uint2 n [[threads_per_grid]], uint2 c [[threadgroups_per_grid]],
                   uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    uint4 v=uint4(p.x+4096*p.y,g.x+4096*g.y,i,c.y+4096*n.y);
    uint4 next=quad_shuffle_down(v,ushort(1));
    out[p.x+p.y*n.x]=(i&3)==3 ? v : next;
}
kernel void exchange(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]],
                     uint i [[thread_index_in_threadgroup]], uint s [[threads_per_threadgroup]]) {
    threadgroup uint v[32];
    v[i]=p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[p]=v[31-i]+s;
}
kernel void quads(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]],
                  uint g [[threadgroup_position_in_grid]], uint s [[threads_per_threadgroup]]) {
    out[p]=quad_shuffle_xor(p,1u)+g*17+s;
}
)MSL";
using U = uint32_t;
struct Case {
    MTLSize grid, local;
    bool threads;
};
static U pack(MTLSize s) { return U(s.width) | (U(s.height) << 10) | (U(s.depth) << 20); }
static void need(bool v, NSString *why) {
    if (!v) {
        fprintf(stderr, "FAIL %s\n", why.UTF8String);
        exit(2);
    }
}
static void graph(id<MTLDevice> d, id<MTLCommandQueue> q, int S, int C, int O, int K, bool residual = false) {
    auto tensor = [&](size_t len, U seed) {
        auto b = [d newBufferWithLength:len * 4 options:MTLResourceStorageModeShared];
        need(b != nil, @"graph buffer");
        for (size_t j = 0; j < len; ++j) {
            seed = seed * 1664525u + 1013904223u;
            ((float *)b.contents)[j] = float(1 + (seed >> 29));
        }
        return b;
    };
    auto in = tensor(S * S * C, 3), wt = tensor(K * K * C * O, 7), out = tensor(S * S * O, 5);
    NSArray *shape = @[ @1, @(S), @(S), @(C) ], *dest = @[ @1, @(S), @(S), @(O) ];
    auto g = [MPSGraph new];
    const auto fp = MPSDataTypeFloat32;
    auto x = [g placeholderWithShape:shape dataType:fp name:nil];
    auto w = [g constantWithData:[NSData dataWithBytes:wt.contents length:wt.length]
                           shape:@[ @(K), @(K), @(C), @(O) ]
                        dataType:fp];
    auto desc = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                                 strideInY:1
                                                           dilationRateInX:1
                                                           dilationRateInY:1
                                                                    groups:1
                                                              paddingStyle:MPSGraphPaddingStyleTF_SAME
                                                                dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                             weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    auto y = [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:desc name:nil];
    if (residual) {
        NSMutableData *bias = [NSMutableData dataWithLength:O * 4];
        for (int o = 0; o < O; o++)
            ((float *)bias.mutableBytes)[o] = -float(240 * o + 256);
        auto b = [g constantWithData:bias shape:@[ @1, @1, @1, @(O) ] dataType:fp];
        y = [g additionWithPrimaryTensor:y secondaryTensor:b name:nil];
        y = [g reLUWithTensor:y name:nil];
        y = [g additionWithPrimaryTensor:x secondaryTensor:y name:nil];
    }
    auto feeds = @{x : [[MPSGraphTensorData alloc] initWithMTLBuffer:in shape:shape dataType:fp]};
    auto outputs = @{y : [[MPSGraphTensorData alloc] initWithMTLBuffer:out shape:dest dataType:fp]};
    std::vector<double> timings;
    for (int r = 0; r < 9; r++)
        @autoreleasepool {
            auto cb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:cb
                               feeds:feeds
                    targetOperations:nil
                   resultsDictionary:outputs
                 executionDescriptor:nil];
            auto root = cb.rootCommandBuffer;
            [cb commit];
            [cb waitUntilCompleted];
            need(root.status == MTLCommandBufferStatusCompleted, root.error.description);
            if (r >= 2)
                timings.push_back(1e6 * (root.GPUEndTime - root.GPUStartTime));
        }
    // Even the largest possible partial sum is exactly representable in FP32.
    auto a = (float *)in.contents, b = (float *)wt.contents, v = (float *)out.contents;
    std::vector<float> row(O);
    for (int i = 0; i < S * S; i++) {
        std::fill(row.begin(), row.end(), 0.f);
        for (int k = 0; k < K * K; k++) {
            int h = i / S + k / K - K / 2, w = i % S + k % K - K / 2;
            if (h < 0 || h >= S || w < 0 || w >= S)
                continue;
            for (int j = 0; j < C; j++)
                for (int o = 0; o < O; o++)
                    row[o] += a[(h * S + w) * C + j] * b[(k * C + j) * O + o];
        }
        if (residual)
            for (int o = 0; o < O; o++)
                row[o] = a[i * C + o] + std::max(0.f, row[o] - float(240 * o + 256));
        for (int o = 0; o < O; o++)
            if (row[o] != v[i * O + o]) {
                fprintf(stderr, "FAIL graph S=%d C=%d O=%d K=%d pixel=%d o=%d got=%g want=%g\n", S, C, O, K, i, o,
                        v[i * O + o], row[o]);
                exit(1);
            }
    }
    std::sort(timings.begin(), timings.end());
    printf("PASS %s K=%d S=%d C=%d O=%d %.3f us (%d exact words)\n", residual ? "residual" : "graph", K, S, C, O,
           timings[3], S * S * O);
    fflush(stdout);
}
int main() {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        auto q = [d newCommandQueue];
        NSError *err = nil;
        auto lib = [d newLibraryWithSource:shader options:nil error:&err];
        need(lib != nil, err.description);
        fprintf(stderr, "device=%s NM_CS_PAIR32=%s\n", d.name.UTF8String, getenv("NM_CS_PAIR32") ?: "default");
        auto pipeline = [&](NSString *name) {
            auto f = [lib newFunctionWithName:name];
            NSError *e = nil;
            auto p = [d newComputePipelineStateWithFunction:f error:&e];
            need(p != nil, e.description);
            return p;
        };
        auto ids = pipeline(@"inspect_ids");
        U cases = 0;
        for (Case c : std::vector<Case>{{{1, 384, 128}, {1, 8, 4}, true},    {{1, 384, 20}, {1, 8, 4}, false},
                                        {{1, 384, 24}, {1, 8, 4}, false},    {{1, 384, 28}, {1, 8, 4}, true},
                                        {{1, 384, 40}, {1, 8, 8}, false},    {{1, 384, 40}, {1, 8, 8}, true},
                                        {{1, 384, 128}, {1, 8, 8}, false},   {{1, 384, 128}, {1, 8, 4}, false},
                                        {{8256, 1, 1}, {64, 1, 1}, true},    {{8256, 1, 1}, {64, 1, 1}, false},
                                        {{64, 136, 1}, {8, 8, 1}, true},     {{64, 136, 1}, {8, 8, 1}, false},
                                        {{1, 1280, 12}, {1, 8, 4}, false},   {{1, 1280, 12}, {1, 8, 4}, true},
                                        {{1, 1280, 16}, {1, 8, 4}, false},   {{1, 1280, 20}, {1, 8, 4}, false},
                                        {{1, 760, 4}, {1, 8, 4}, true},      {{1, 760, 4}, {1, 8, 4}, false},
                                        {{1, 1024, 4}, {1, 8, 4}, false},    {{1, 1032, 4}, {1, 8, 4}, false},
                                        {{2080, 1, 1}, {32, 1, 1}, false},   {{2080, 1, 1}, {32, 1, 1}, true},
                                        {{1, 384, 8}, {1, 8, 4}, true},      {{12, 24, 6}, {2, 8, 2}, false},
                                        {{12, 24, 6}, {4, 4, 2}, true},      {{12, 24, 6}, {4, 8, 1}, false},
                                        {{12, 24, 3}, {4, 8, 1}, true},      {{1, 384, 8}, {1, 8, 4}, false},
                                        {{12, 24, 6}, {4, 8, 1}, true},      {{12, 24, 6}, {2, 8, 2}, true},
                                        {{12, 24, 6}, {4, 4, 2}, false},     {{1, 112, 32}, {1, 8, 4}, true},
                                        {{131072, 1, 1}, {32, 1, 1}, false}, {{24, 24, 6}, {4, 8, 2}, true}}) {
            @autoreleasepool {
                auto n = c.grid, t = c.local;
                MTLSize g = {n.width / t.width, n.height / t.height, n.depth / t.depth};
                size_t count = n.width * n.height * n.depth;
                auto b = [d newBufferWithLength:count * 64 + 512 options:MTLResourceStorageModeShared];
                need(b != nil, @"output");
                memset(b.contents, 0xa5, b.length);
                U ext[] = {U(n.width), U(n.height), U(n.depth), ++cases};
                auto cb = [q commandBuffer];
                auto e = [cb computeCommandEncoder];
                [e setComputePipelineState:ids];
                [e setBuffer:b offset:256 atIndex:0];
                [e setBytes:ext length:sizeof(ext) atIndex:1];
                if (c.threads)
                    [e dispatchThreads:n threadsPerThreadgroup:t];
                else
                    [e dispatchThreadgroups:g threadsPerThreadgroup:t];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                need(cb.status == MTLCommandBufferStatusCompleted, cb.error.description);
                U *data = static_cast<U *>(b.contents);
                for (unsigned j = 0; j < 64; ++j)
                    need(data[j] == 0xa5a5a5a5u && data[64 + 16 * count + j] == 0xa5a5a5a5u, @"guard");
                for (U z = 0; z < n.depth; ++z)
                    for (U y = 0; y < n.height; ++y)
                        for (U x = 0; x < n.width; ++x) {
                            U a = x % t.width, r = y % t.height, h = z % t.depth;
                            U ref[] = {x,
                                       y,
                                       z,
                                       U(a + t.width * (r + t.height * h)),
                                       a,
                                       r,
                                       h,
                                       U(n.width),
                                       U(x / t.width),
                                       U(y / t.height),
                                       U(z / t.depth),
                                       U(n.height),
                                       pack(t),
                                       pack(g),
                                       U(n.depth),
                                       cases};
                            size_t i = x + n.width * (y + n.height * z);
                            for (U j = 0; j < 16; j++)
                                if (data[64 + 16 * i + j] != ref[j]) {
                                    fprintf(stderr, "FAIL case=%u pos=%u,%u,%u field=%u got=%u want=%u\n", cases,
                                            x, y, z, j, data[64 + 16 * i + j], ref[j]);
                                    return 1;
                                }
                        }
                printf("PASS %s grid=%zux%zux%zu local=%zux%zux%zu %.3f us\n", c.threads ? "threads" : "groups",
                       n.width, n.height, n.depth, t.width, t.height, t.depth,
                       1e6 * (cb.GPUEndTime - cb.GPUStartTime));
            }
        }
        auto shift = pipeline(@"shift4");
        for (MTLSize n : {MTLSizeMake(480, 72, 1), MTLSizeMake(32, 288, 1), MTLSizeMake(48, 200, 1)}) {
            auto b = [d newBufferWithLength:n.width * n.height * 16 + 512 options:MTLResourceStorageModeShared];
            memset(b.contents, 0xa5, b.length);
            auto cb = [q commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:shift];
            [e setBuffer:b offset:256 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(n.width / 4, n.height / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(4, 8, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            need(cb.status == MTLCommandBufferStatusCompleted, cb.error.description);
            U *words = (U *)b.contents;
            for (U j = 0; j < 64; j++)
                need(words[j] == 0xa5a5a5a5 && words[64 + 4 * n.width * n.height + j] == 0xa5a5a5a5,
                     @"quad guard");
            for (U y = 0; y < n.height; y++)
                for (U x = 0; x < n.width; x++) {
                    U xx = x + ((x & 3) != 3);
                    U ref[] = {xx + 4096 * y, x / 4 + 4096 * (y / 8), xx % 4 + 4 * (y % 8),
                               U(n.height / 8 + 4096 * n.height)};
                    U *v = words + 64 + 4 * (x + n.width * y);
                    for (U j = 0; j < 4; j++)
                        if (v[j] != ref[j]) {
                            fprintf(stderr, "FAIL shift4 %u,%u field=%u got=%u want=%u\n", x, y, j, v[j], ref[j]);
                            return 1;
                        }
                }
            printf("PASS shift4 %zux%zu\n", n.width, n.height);
        }
        for (NSString *key in @[ @"exchange", @"quads" ]) {
            auto p = pipeline(key);
            auto b = [d newBufferWithLength:2048 * 4 options:MTLResourceStorageModeShared];
            auto cb = [q commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:p];
            [e setBuffer:b offset:0 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            need(cb.status == MTLCommandBufferStatusCompleted, cb.error.description);
            for (U i = 0; i < 2048; ++i) {
                U want = ([key isEqualToString:@"exchange"] ? (i ^ 31u) : ((i ^ 1u) + 17 * (i / 32))) + 32;
                if (static_cast<U *>(b.contents)[i] != want) {
                    fprintf(stderr, "FAIL %s lane %u\n", key.UTF8String, i);
                    return 1;
                }
            }
            printf("PASS %s\n", key.UTF8String);
        }
        graph(d, q, 48, 64, 64, 3, true);
        struct Shape {
            int s, c, o, k;
        };
        for (Shape a : std::vector<Shape>{{24, 64, 96, 1},
                                          {24, 64, 960, 1},
                                          {40, 64, 96, 1},
                                          {48, 64, 32, 1},
                                          {48, 64, 64, 1},
                                          {80, 96, 96, 1},
                                          {96, 64, 96, 1},
                                          {64, 32, 32, 3},
                                          {72, 32, 32, 3},
                                          {96, 32, 32, 3},
                                          {80, 96, 96, 3},
                                          {48, 64, 64, 3}})
            @autoreleasepool {
                graph(d, q, a.s, a.c, a.o, a.k);
            }
    }
}
