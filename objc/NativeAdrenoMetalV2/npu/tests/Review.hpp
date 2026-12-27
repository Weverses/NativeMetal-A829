// SPDX-License-Identifier: MIT
// The four application-level counterexamples from the independent review.
// The first four calls qualify on inputs that hide the bug. The fifth is
// the original counterexample; later calls also exercise the trusted path.
#pragma once

#include <unistd.h>
#include "Retry.hpp"

// A completion handler keeps a run on Metal; a descriptor that only waits doesn't.
static MPSGraphExecutionDescriptor *metalOnly() {
    auto desc = [MPSGraphExecutionDescriptor new];
    desc.waitUntilCompleted = YES;
    desc.completionHandler = ^(Results,NSError *) {};
    return desc;
}
static MPSGraphExecutionDescriptor *waitOnly() {
    auto desc = [MPSGraphExecutionDescriptor new];
    desc.waitUntilCompleted = YES;
    return desc;
}
static void requireMetal() {
    if (gpuOnly || (!decision().used && !decision().compared &&
                    !strcmp(decision().reason,"async-encode-or-descriptor"))) return;
    printf("FAIL the GPU reference took the route %s\n",decision().reason);
    exit(1);
}
static Results gpuReference(MPSGraph *g, id<MTLCommandQueue> q, Results feeds, NSArray *targets) {
    auto r = [g runAsyncWithMTLCommandQueue:q feeds:feeds targetTensors:targets targetOperations:nil executionDescriptor:metalOnly()];
    requireMetal();
    return r;
}

static bool reviewGraph(const char *name) {
    bool arg = !strcmp(name,"fp32-argmax"), batch = !strcmp(name,"batch-pool");
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto shape = arg ? @[@1,@2] : batch ? @[@2,@1,@2,@2] : @[@1,@2,@2,@2];
    auto x = [g placeholderWithShape:shape dataType:f32 name:nil];
    Tensor y;
    if (arg) y = [g reductionArgMaximumWithTensor:x axis:1 name:nil];
    else if (batch) {
        auto desc = [MPSGraphPooling2DOpDescriptor descriptorWithKernelWidth:1 kernelHeight:1
                     strideInX:1 strideInY:1 paddingStyle:MPSGraphPaddingStyleTF_VALID dataLayout:nhwc];
        y = [g maxPooling2DWithSourceTensor:x descriptor:desc name:nil];
    } else {
        float a[] = {1,2};
        auto shape = @[@1,@2,@1,@1];
        bool fused = !strcmp(name,"spatial-bias-reshape");
        auto c = [g constantWithData:[NSData dataWithBytes:a length:sizeof a] shape:fused ? @[@2] : shape dataType:f32];
        Tensor t = x;
        if (fused) {
            c = [g reshapeTensor:c withShape:shape name:nil];
            float identity[] = {1,0,0,1};
            auto w = [g constantWithData:[NSData dataWithBytes:identity length:sizeof identity]
                                   shape:@[@1,@1,@2,@2] dataType:f32];
            auto desc = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1
                         dilationRateInX:1 dilationRateInY:1 groups:1 paddingStyle:MPSGraphPaddingStyleTF_VALID
                         dataLayout:nhwc weightsLayout:hwio];
            t = [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:desc name:nil];
        }
        y = [g reLUWithTensor:[g additionWithPrimaryTensor:t secondaryTensor:c name:nil] name:nil];
    }
    auto buf = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    auto td = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:shape dataType:f32];
    auto feeds = @{x:td};
    bool ok = true;
    unsigned served = 0;
    nm_npu::Quality worst;
    RetryWindow retry;
    for (int i = 0; i < 9;) @autoreleasepool {
        float *v = (float *)buf.contents;
        if (arg) { v[0] = 1; v[1] = i < 4 ? 2.f : 1.0001f; }
        else for (int j = 0; j < 8; ++j)
            v[j] = batch ? (i < 4 ? 8.f : float((j+i-4)%8+1)) : (i < 4 ? -3.f : (i-4)*.25f);
        auto ref = gpuReference(g,q,feeds,@[y])[y];
        auto out = [g runWithMTLCommandQueue:q feeds:feeds targetTensors:@[y] targetOperations:nil][y];
        auto d = decision();
        if (!ref || !out) return false;
        served += d.used;
        float a[8]{}, b[8]{};
        [ref.mpsndarray readBytes:a strideBytes:nullptr];
        [out.mpsndarray readBytes:b strideBytes:nullptr];
        if (arg) {
            if (memcmp(a,b,4)) worst.exact = false;
            ok &= !d.used;
        } else worst.compare(a,b,8);
        ok &= worst.acceptable();
        if (!retry.advance(name,d,i)) return false;
    }
    printf("%s %s npu_checked=%u worst_l2=%.8g integer_exact=%u eagain=%u reason=%s\n",
           ok?"PASS":"FAIL",name,served,worst.l2,worst.exact,retry.count,decision().reason);
    return ok;
}

static bool reviewMatrix() {
    constexpr int n = 16;
    auto q = [device newCommandQueue];
    auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:n rowBytes:4*n dataType:f32];
    auto mm = [[MPSMatrixMultiplication alloc] initWithDevice:device resultRows:n resultColumns:n interiorColumns:n];
    auto make = [&] {
        auto b = [device newBufferWithLength:n*n*4 options:MTLResourceStorageModeShared];
        memset(b.contents,0,b.length);
        return [[MPSMatrix alloc] initWithBuffer:b descriptor:desc];
    };
    auto a = make(), b = make(), y = make(), ref = make();
    auto left = (float *)a.data.contents, right = (float *)b.data.contents;
    left[1] = -1;
    right[0] = right[n] = 1;
    nm_npu::Quality worst;
    unsigned served = 0;
    RetryWindow retry;
    for (int i = 0; i < 9;) @autoreleasepool {
        left[0] = i < 4 ? 2.f : 1.0001f;
        for (MPSMatrix *dst in @[ref,y]) {
            auto cb = q.commandBuffer;
            if (dst == ref) [cb addCompletedHandler:^(id<MTLCommandBuffer>) {}];
            [mm encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:dst];
            [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return false;
        }
        served += decision().used;
        worst.compare((float *)ref.data.contents,(float *)y.data.contents,n*n);
        if (!retry.advance("matrix-cancellation",decision(),i)) return false;
    }
    printf("%s matrix-cancellation npu_checked=%u worst_l2=%.8g eagain=%u reason=%s\n",
           worst.acceptable()?"PASS":"FAIL",served,worst.l2,retry.count,decision().reason);
    return worst.acceptable();
}

static int review(const char *name) {
    int found = 0, failures = 0;
    for (auto label : {"fp32-argmax","spatial-broadcast","batch-pool","matrix-cancellation","spatial-bias-reshape"}) {
        if (name && strcmp(name,label)) continue;
        ++found;
        @autoreleasepool {
            failures += !(!strcmp(label,"matrix-cancellation") ? reviewMatrix() : reviewGraph(label));
        }
    }
    return found ? failures != 0 : 64;
}
