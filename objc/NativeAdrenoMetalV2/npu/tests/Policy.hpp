// SPDX-License-Identifier: MIT
#pragma once
static int precision() {
    int failed = 0;
    for (auto type : {MPSDataTypeFloat16,f32}) @autoreleasepool {
        auto g = [MPSGraph new];
        auto sh = @[@1,@5,@7,@3];
        auto x = [g placeholderWithShape:sh dataType:type name:nil];
        auto y = [g reLUWithTensor:x name:nil];
        auto td = [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer(sh) shape:sh dataType:type];
        auto feeds = @{x:td};
        bool half = type == MPSDataTypeFloat16;
        failed += !check(half?"fp16-real":"fp32-real",g,feeds,@[y]);
        bool consent = expectsFP32();
        if (half || consent) failed += !profile().submissions;
        else failed += strcmp(decision().reason,"fp32-needs-consent") != 0 || profile().submissions;
        if (!half) {
            auto options = [MPSGraphCompilationDescriptor new];
            options.reducedPrecisionFastMath = MPSGraphReducedPrecisionFastMathAllowFP16Intermediates;
            failed += !check("fp32-winograd-hint",g,feeds,@[y],samplesPerCase,false,true,false,options);
            if (!consent) failed += strcmp(decision().reason,"fp32-needs-consent") != 0 || profile().submissions;
        }
        auto zero = [g constantWithScalar:0 dataType:type];
        auto predicate = [g lessThanWithPrimaryTensor:x secondaryTensor:zero name:nil];
        auto select = [g selectWithPredicateTensor:predicate truePredicateTensor:zero falsePredicateTensor:x name:nil];
        failed += !check(half?"fp16-select":"fp32-select",g,feeds,@[select]);
        if (half) failed += !profile().submissions;
        else failed += profile().submissions != 0 ||
                       strcmp(decision().reason,consent?"fp32-discrete":"fp32-needs-consent") != 0;
        auto index = [g reductionArgMaximumWithTensor:x axis:3 name:nil];
        failed += !check(half?"fp16-index":"fp32-index",g,feeds,@[index]);
        if (half) failed += !profile().submissions;
        else failed += profile().submissions != 0 ||
                       strcmp(decision().reason,consent?"fp32-discrete":"fp32-needs-consent") != 0;
    }
    return failed != 0;
}

#if OPD_NPU_SIMULATOR
static int outputStorage() {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto sh = @[@7,@13];
    auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
    auto y = [g negativeWithTensor:x name:nil];
    auto z = [g reLUWithTensor:x name:nil];
    auto targets = @[y,z];
    auto feeds = @{x:data(sh)};
    auto dest = @{y:data(sh),z:data(sh)};
    bool ok = true;
    Oracle oracle;
    for (int i = 0; i < 4; ++i) @autoreleasepool {
        if (i == 3) disconnectSession();
        auto live = freshFeeds(feeds,i);
        auto ref = gpuReference(g,q,live,targets);
        [g runWithMTLCommandQueue:q feeds:live targetOperations:nil resultsDictionary:dest];
        auto s = lastSample();
        bool cold = i == 0 || i == 3;
        ok &= decision().compared && s.allocations == (cold ? 2 : 0) && s.private_hits == (cold ? 0 : 2);
        ok &= oracle.answers(ref,dest,targets,false);
    }
    // Keep only a derived array from a published answer. Its storage must
    // not be loaned to a later call when the tensor dictionary disappears.
    MPSNDArray *held = nil;
    std::vector<float> saved;
    for (int i = 0; i < samplesPerCase; ++i) @autoreleasepool {
        auto live = freshFeeds(feeds,i);
        auto ref = gpuReference(g,q,live,targets);
        auto out = [g runWithMTLCommandQueue:q feeds:live targetTensors:targets targetOperations:nil];
        auto d = decision();
        ok &= !lastSample().private_hits && oracle.answers(ref,out,targets,d.used);
        if (held) {
            std::vector<float> copy(saved.size());
            [held readBytes:copy.data() strideBytes:nullptr];
            ok &= copy == saved;
        } else if (d.used) {
            held = out[y].mpsndarray;
            saved = read(out[y]);
        }
    }
    ok &= oracle.checked >= 2;
    printf("%s private staging reuse, reset and retained NDArray npu_checked=%u worst_l2=%.8g\n",
           ok?"PASS":"FAIL",oracle.checked,oracle.worst.l2);
    return !ok;
}

static int rechecks() {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto sh = @[@7,@13];
    auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
    auto y = [g reLUWithTensor:x name:nil];
    auto b = buffer(sh);
    auto td = [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:sh dataType:f32];
    auto feeds = @{x:td};
    bool ok = true;
    Oracle oracle;
    auto run = [&](float peak, const char *reason) {
        std::fill_n((float *)b.contents,count(sh),peak);
        auto ref = gpuReference(g,q,feeds,@[y]);
        auto actual = [g runWithMTLCommandQueue:q feeds:feeds targetTensors:@[y] targetOperations:nil];
        auto d = decision();
        if (strcmp(d.reason,reason) || !oracle.answers(ref,actual,@[y],d.used)) {
            printf("FAIL recheck call=%llu expected=%s got=%s\n",d.calls,reason,d.reason);
            ok = false;
        }
    };
    auto qualify = [&] {
        run(1,"verified"); run(1,"warm"); run(1,"warm"); run(1,"qualified");
    };
    qualify();
    run(70000,"input-range"); // call 5 cannot verify; call 6 still must
    run(1,"rechecked"); run(1,"verified-fast");
    run(1,"rechecked");       // call 8
    run(.125f,"verified-fast"); // exactly 1/8 is not a shrink
    run(.0625f,"input-shrink");
    run(0,"input-zero-change"); run(0,"verified-fast");
    run(.5f,"input-zero-change"); run(3,"input-growth");
    run(1,"verified-fast"); run(1,"rechecked");
    disconnectSession();
    qualify();
    run(1,"rechecked"); run(1,"verified-fast");
    printf("%s due until verified, shrink, zero crossings, generation reset: npu_checked=%u worst_l2=%.8g\n",
           ok?"PASS":"FAIL",oracle.checked,oracle.worst.l2);
    return !ok;
}
#else
// NativeMetal, unlike Apple's host GPU, submits on an implicit wait.
static int implicitSubmission() {
    auto q = [device newCommandQueue];
    constexpr int n = 16;
    auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:n rowBytes:4*n dataType:f32];
    auto mm = [[MPSMatrixMultiplication alloc] initWithDevice:device resultRows:n resultColumns:n interiorColumns:n];
    auto make = [&] {
        auto b = [device newBufferWithLength:n*n*4 options:MTLResourceStorageModeShared];
        memset(b.contents,0,b.length);
        return [[MPSMatrix alloc] initWithBuffer:b descriptor:desc];
    };
    auto a = make(), b = make(), y = make(), ref = make();
    auto g = [MPSGraph new];
    auto sh = @[@(n),@(n)];
    auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
    auto z = [g negativeWithTensor:x name:nil];
    auto input = [[MPSGraphTensorData alloc] initWithMTLBuffer:y.data shape:sh dataType:f32];
    bool ok = true;
    Oracle oracle;
    RetryWindow retry;
    for (int i = 0; i < samplesPerCase;) @autoreleasepool {
        randomInput(a.data.contents,n*n,f32,i,0);
        randomInput(b.data.contents,n*n,f32,i,1);
        auto reference = q.commandBuffer;
        [reference addCompletedHandler:^(id<MTLCommandBuffer>) {}];
        [mm encodeToCommandBuffer:reference leftMatrix:a rightMatrix:b resultMatrix:ref];
        [reference commit]; [reference waitUntilCompleted];
        memset(y.data.contents,0xff,n*n*4);
        auto cb = q.commandBuffer;
        [mm encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:y];
        if (i%2) [cb waitUntilCompleted]; else [cb waitUntilScheduled];
        auto d = decision();
        auto result = [g runWithMTLCommandQueue:q feeds:@{x:input} targetTensors:@[z] targetOperations:nil][z];
        auto graph = decision();
        [cb waitUntilCompleted];
        if (!result || cb.status != MTLCommandBufferStatusCompleted ||
            reference.status != MTLCommandBufferStatusCompleted) return 1;
        auto expected = gpuReference(g,q,@{x:input},@[z])[z];
        auto r = read(result), e = read(expected);
        ok &= oracle.compare(ref.data.contents,y.data.contents,f32,n*n,d.used);
        ok &= oracle.compare(e.data(),r.data(),f32,n*n,graph.used);
        oracle.checked += d.used + graph.used;
        if (!retry.advance("implicit",!strcmp(d.reason,"EAGAIN") ? d : graph,i)) return 1;
    }
    printf("%s implicit scheduled/completed GEMM and same-queue graph npu_checked=%u worst_l2=%.8g eagain=%u\n",
           ok?"PASS":"FAIL",oracle.checked,oracle.worst.l2,retry.count);
    return !ok;
}
#endif
