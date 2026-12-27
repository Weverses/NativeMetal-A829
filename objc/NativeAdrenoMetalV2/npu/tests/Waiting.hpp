// SPDX-License-Identifier: MIT
#pragma once

// runAsync with a descriptor that only waits is served like run. Whatever needs
// Metal's own execution stays there, also on a graph the DSP already serves,
// and keeps its handlers and events.
@interface NMCheckDescriptor : MPSGraphExecutionDescriptor
@end
@implementation NMCheckDescriptor
@end
@interface NMCheckOptions : MPSGraphCompilationDescriptor
@end
@implementation NMCheckOptions
- (id)copyWithZone:(NSZone *)zone { return self; }
@end

static Results runWaiting(MPSGraph *g, id<MTLCommandQueue> q, Results feeds, Tensor y, bool supplied,
                          NSArray *operations, MPSGraphExecutionDescriptor *desc) {
    if (!supplied)
        return [g runAsyncWithMTLCommandQueue:q feeds:feeds targetTensors:@[y] targetOperations:operations executionDescriptor:desc];
    auto dest = @{y:data(y.shape)};
    [g runAsyncWithMTLCommandQueue:q feeds:feeds targetOperations:operations resultsDictionary:dest executionDescriptor:desc];
    return dest;
}
static int waiting() {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto sh = @[@7,@13];
    auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
    auto y = [g negativeWithTensor:x name:nil];
    auto shape = @{x:data(sh)};
    bool ok = true;
    unsigned served[2]{}, slower = 0;
    Oracle oracle;
    for (int supplied : {0,1}) {
        RetryWindow retry;
        for (int i = 0; i < samplesPerCase;) @autoreleasepool {
            auto live = freshFeeds(shape,i);
            auto ref = gpuReference(g,q,live,@[y]);
            auto desc = waitOnly();
            // A compilation level, as Geekbench 7 sets it, changes no result.
            auto options = [MPSGraphCompilationDescriptor new];
            options.optimizationLevel = i%2 ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
            if (i%3) desc.compilationDescriptor = options;
            auto r = runWaiting(g,q,live,y,supplied,nil,desc);
            auto d = decision();
            served[supplied] += d.used;
            if (!oracle.answers(ref,r,@[y],d.used) || (!gpuOnly && !strcmp(d.reason,"async-encode-or-descriptor"))) {
                printf("FAIL waiting supplied=%d sample=%d reason=%s\n",supplied,i,d.reason);
                ok = false;
            }
            if (!retry.advance("waiting",d,i)) return 1;
        }
        bool slow = !strcmp(decision().reason,"slower");
        slower += slow;
        ok &= gpuOnly || slow || served[supplied];
    }

    // Each case changes one thing of a descriptor that would be served.
    using Change = void (^)(MPSGraphExecutionDescriptor *, MPSGraphCompilationDescriptor *);
    auto finished = dispatch_semaphore_create(0), scheduled = dispatch_semaphore_create(0);
    auto passed = [device newSharedEvent], raised = [device newSharedEvent];
    passed.signaledValue = 1;
    __block uint64_t expected = 0;
    auto option = [](NSString *key, id value) -> Change {
        return ^(MPSGraphExecutionDescriptor *, MPSGraphCompilationDescriptor *c) { [c setValue:value forKey:key]; };
    };
    auto control = [](NSString *key, id value) -> Change {
        return ^(MPSGraphExecutionDescriptor *e, MPSGraphCompilationDescriptor *) { [e setValue:value forKey:key]; };
    };
    auto callable = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
        feeds:@{x:[[MPSGraphShapedType alloc] initWithShape:sh dataType:f32]} targetTensors:@[y] targetOperations:nil compilationDescriptor:nil];
    std::vector<std::pair<const char *,Change>> cases{
        {"no-wait",^(MPSGraphExecutionDescriptor *e, MPSGraphCompilationDescriptor *) { e.waitUntilCompleted = NO; }},
        {"completion-handler",^(MPSGraphExecutionDescriptor *e, MPSGraphCompilationDescriptor *) {
            e.completionHandler = ^(Results r, NSError *error) { if (r[y] && !error) dispatch_semaphore_signal(finished); }; }},
        {"scheduled-handler",^(MPSGraphExecutionDescriptor *e, MPSGraphCompilationDescriptor *) {
            e.scheduledHandler = ^(Results, NSError *error) { if (!error) dispatch_semaphore_signal(scheduled); }; }},
        {"wait-event",^(MPSGraphExecutionDescriptor *e, MPSGraphCompilationDescriptor *) { [e waitForEvent:passed value:1]; }},
        {"signal-event",^(MPSGraphExecutionDescriptor *e, MPSGraphCompilationDescriptor *) {
            [e signalEvent:raised atExecutionEvent:MPSGraphExecutionStageCompleted value:++expected]; }},
        {"no-synchronization",control(@"disableSynchronizeResults",@YES)},
        {"execution-report",control(@"generateRuntimeExecutionReport",@YES)},
        {"power-event",^(MPSGraphExecutionDescriptor *e, MPSGraphCompilationDescriptor *) {
            SEL sel = sel_registerName("waitForANEPrePowerUpEvent:value:");
            using Fn = void (*)(id,SEL,id,uint64_t);
            Fn wait = [e respondsToSelector:sel] ? reinterpret_cast<Fn>([e methodForSelector:sel]) : nullptr;
            if (wait) wait(e,sel,passed,1);
            else e.waitUntilCompleted = NO; }},
        {"compute-devices",option(@"allowedComputeDevices",@1)},
        {"compilation-handler",^(MPSGraphExecutionDescriptor *, MPSGraphCompilationDescriptor *c) {
            c.compilationCompletionHandler = ^(MPSGraphExecutable *, NSError *) {}; }},
        {"callables",^(MPSGraphExecutionDescriptor *, MPSGraphCompilationDescriptor *c) { c.callables = @{@"f":callable}; }},
        {"wait-for-compilation",option(@"waitForCompilationCompletion",@YES)},
        {"fast-math",^(MPSGraphExecutionDescriptor *, MPSGraphCompilationDescriptor *c) {
            c.reducedPrecisionFastMath = MPSGraphReducedPrecisionFastMathAllowFP16Intermediates; }},
        {"no-type-inference",^(MPSGraphExecutionDescriptor *, MPSGraphCompilationDescriptor *c) { [c disableTypeInference]; }},
        {"nil",nil}, {"target-operation",nil}, {"execution-subclass",nil}, {"compilation-subclass",nil}};
    int n = samplesPerCase, checked = 0;
    for (auto &[name,change] : cases) for (int supplied : {0,1}) @autoreleasepool {
        auto live = freshFeeds(shape,n++);
        auto ref = gpuReference(g,q,live,@[y]);
        auto desc = waitOnly();
        auto options = [MPSGraphCompilationDescriptor new];
        if (!strcmp(name,"execution-subclass")) { desc = [NMCheckDescriptor new]; desc.waitUntilCompleted = YES; }
        if (!strcmp(name,"compilation-subclass")) options = [NMCheckOptions new];
        if (change) change(desc,options);
        desc.compilationDescriptor = options;
        if (!strcmp(name,"nil")) desc = nil;
        auto r = runWaiting(g,q,live,y,supplied,strcmp(name,"target-operation") ? nil : @[y.operation],desc);
        auto d = decision();
        // Some of these calls return early. Drain the queue before reading.
        auto cb = q.commandBuffer;
        [cb commit]; [cb waitUntilCompleted];
        bool good = !d.used && !d.compared && (gpuOnly || !strcmp(d.reason,"async-encode-or-descriptor")) &&
                    oracle.answers(ref,r,@[y],false);
        if (!good) printf("FAIL waiting: %s supplied=%d used=%u reason=%s\n",name,supplied,d.used,d.reason);
        ok &= good;
        ++checked;
    }
    // The producer writes the input only after the call has started. A run
    // that overlooks the event returns the negated old contents.
    for (int supplied : {0,1}) @autoreleasepool {
        auto late = [device newBufferWithLength:count(sh)*4 options:MTLResourceStorageModeShared];
        memset(late.contents,0,late.length);
        auto event = [device newSharedEvent];
        auto desc = waitOnly();
        [desc waitForEvent:event value:3];
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW,50*NSEC_PER_MSEC),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
            for (size_t i = 0; i < count(sh); ++i) ((float *)late.contents)[i] = i+1;
            event.signaledValue = 3;
        });
        auto r = runWaiting(g,q,@{x:[[MPSGraphTensorData alloc] initWithMTLBuffer:late shape:sh dataType:f32]},y,supplied,nil,desc);
        auto d = decision();
        auto out = read(r[y]);
        bool good = !d.used && out[0] == -1 && out[count(sh)-1] == -float(count(sh));
        if (!good) printf("FAIL waiting: late producer supplied=%d reason=%s first=%g\n",supplied,d.reason,out[0]);
        ok &= good;
        ++checked;
    }
    // Earlier work on the same queue writes the input, but only after a delay.
    // The graph has to see it. Its completion handler clears the input again:
    // that work is committed after the graph and must not overtake it.
    for (int i = 0; i < 6; ++i) @autoreleasepool {
        auto from = freshFeeds(shape,40+i), expected = gpuReference(g,q,from,@[y]);
        auto into = [device newBufferWithLength:count(sh)*4 options:MTLResourceStorageModeShared];
        memset(into.contents,0,into.length);
        auto source = [device newBufferWithLength:into.length options:MTLResourceStorageModeShared];
        auto values = read(from[x]);
        memcpy(source.contents,values.data(),source.length);
        auto event = [device newSharedEvent];
        auto cb = q.commandBuffer;
        [cb encodeWaitForEvent:event value:1];
        auto blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:source sourceOffset:0 toBuffer:into destinationOffset:0 size:into.length];
        [blit endEncoding];
        auto later = dispatch_semaphore_create(0);
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
            auto clear = q.commandBuffer;
            auto fill = [clear blitCommandEncoder];
            [fill fillBuffer:into range:NSMakeRange(0,into.length) value:0];
            [fill endEncoding];
            [clear commit];
            dispatch_semaphore_signal(later);
        }];
        [cb commit];
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW,20*NSEC_PER_MSEC),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
            event.signaledValue = 1; });
        auto live = @{x:[[MPSGraphTensorData alloc] initWithMTLBuffer:into shape:sh dataType:f32]};
        auto r = i%2 ? runWaiting(g,q,live,y,i%4 == 1,nil,waitOnly()) :
                       [g runWithMTLCommandQueue:q feeds:live targetTensors:@[y] targetOperations:nil];
        auto d = decision();
        bool good = oracle.answers(expected,r,@[y],d.used) && cb.status == MTLCommandBufferStatusCompleted &&
                    (gpuOnly || !strcmp(d.reason,"outstanding-command-buffer"));
        good &= !dispatch_semaphore_wait(later,dispatch_time(DISPATCH_TIME_NOW,5*NSEC_PER_SEC));
        auto last = q.commandBuffer;
        [last commit]; [last waitUntilCompleted];
        if (!good) printf("FAIL waiting: earlier work on the queue sample=%d used=%u reason=%s\n",i,d.used,d.reason);
        ok &= good;
        ++checked;
    }
    auto deadline = dispatch_time(DISPATCH_TIME_NOW,5*NSEC_PER_SEC);
    bool handlers = true;
    for (int i = 0; i < 2; ++i)
        handlers &= !dispatch_semaphore_wait(finished,deadline) && !dispatch_semaphore_wait(scheduled,deadline);
    for (int i = 0; i < 500 && raised.signaledValue < expected; ++i) usleep(10000);
    bool events = expected == 2 && raised.signaledValue == expected;
    ok &= handlers && events;
    printf("%s waiting descriptor served=%u+%u%s, %d other runs on Metal, handlers=%d events=%d npu_checked=%u worst_l2=%.8g\n",
           ok?"PASS":"FAIL",served[0],served[1],slower?" (slower)":"",checked,handlers,events,oracle.checked,oracle.worst.l2);
    return !ok;
}
