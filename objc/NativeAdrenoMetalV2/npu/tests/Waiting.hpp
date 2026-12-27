// SPDX-License-Identifier: MIT
#pragma once

// runAsync with a descriptor that only waits is served like run. Whatever needs
// Metal's own execution stays there, also on a graph the DSP already serves,
// and keeps its handlers and events.
@interface NMCheckDescriptor : MPSGraphExecutionDescriptor
@end
@implementation NMCheckDescriptor
@end

static int waiting() {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto sh = @[@7,@13];
    auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
    auto y = [g negativeWithTensor:x name:nil];
    auto shape = @{x:data(sh)};
    auto dest = @{y:data(sh)};
    bool ok = true;
    unsigned served[2]{};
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
            desc.compilationDescriptor = options;
            Results r = dest;
            if (supplied) [g runAsyncWithMTLCommandQueue:q feeds:live targetOperations:nil resultsDictionary:dest executionDescriptor:desc];
            else r = [g runAsyncWithMTLCommandQueue:q feeds:live targetTensors:@[y] targetOperations:nil executionDescriptor:desc];
            auto d = decision();
            served[supplied] += d.used;
            if (!oracle.answers(ref,r,@[y],d.used) || (!gpuOnly && !strcmp(d.reason,"async-encode-or-descriptor"))) {
                printf("FAIL waiting supplied=%d sample=%d reason=%s\n",supplied,i,d.reason);
                ok = false;
            }
            if (!retry.advance("waiting",d,i)) return 1;
        }
    }
    bool slower = !strcmp(decision().reason,"slower");
    ok &= gpuOnly || slower || (served[0] && served[1]);

    auto finished = dispatch_semaphore_create(0), scheduled = dispatch_semaphore_create(0);
    auto passed = [device newSharedEvent], raised = [device newSharedEvent];
    passed.signaledValue = 1;
    std::vector<std::pair<const char *,MPSGraphExecutionDescriptor *>> cases{{"no-descriptor",nil},
        {"no-wait",[MPSGraphExecutionDescriptor new]},{"completion-handler",waitOnly()},{"scheduled-handler",waitOnly()},
        {"wait-event",waitOnly()},{"signal-event",waitOnly()},{"compilation-handler",waitOnly()},
        {"subclass",[NMCheckDescriptor new]},{"target-operation",waitOnly()}};
    cases[2].second.completionHandler = ^(Results r, NSError *e) { if (r[y] && !e) dispatch_semaphore_signal(finished); };
    cases[3].second.scheduledHandler = ^(Results, NSError *e) { if (!e) dispatch_semaphore_signal(scheduled); };
    [cases[4].second waitForEvent:passed value:1];
    [cases[5].second signalEvent:raised atExecutionEvent:MPSGraphExecutionStageCompleted value:7];
    auto options = [MPSGraphCompilationDescriptor new];
    options.compilationCompletionHandler = ^(MPSGraphExecutable *, NSError *) {};
    cases[6].second.compilationDescriptor = options;
    cases[7].second.waitUntilCompleted = YES;
    int n = samplesPerCase;
    for (auto &[name,desc] : cases) @autoreleasepool {
        auto live = freshFeeds(shape,n++);
        auto ref = gpuReference(g,q,live,@[y]);
        auto operations = strcmp(name,"target-operation") ? nil : @[y.operation];
        auto r = [g runAsyncWithMTLCommandQueue:q feeds:live targetTensors:@[y] targetOperations:operations executionDescriptor:desc];
        auto d = decision();
        // Some of these calls return early. Drain the queue before reading.
        auto cb = q.commandBuffer;
        [cb commit]; [cb waitUntilCompleted];
        bool good = !d.used && !d.compared && (gpuOnly || !strcmp(d.reason,"async-encode-or-descriptor")) &&
                    oracle.answers(ref,r,@[y],false);
        if (!good) printf("FAIL waiting: %s used=%u reason=%s\n",name,d.used,d.reason);
        ok &= good;
    }
    auto deadline = dispatch_time(DISPATCH_TIME_NOW,5*NSEC_PER_SEC);
    bool handlers = !dispatch_semaphore_wait(finished,deadline) && !dispatch_semaphore_wait(scheduled,deadline);
    for (int i = 0; i < 500 && raised.signaledValue != 7; ++i) usleep(10000);
    bool events = raised.signaledValue == 7;
    ok &= handlers && events;
    printf("%s waiting descriptor served=%u+%u%s, nine other forms on Metal, handlers=%d events=%d npu_checked=%u worst_l2=%.8g\n",
           ok?"PASS":"FAIL",served[0],served[1],slower?" (slower)":"",handlers,events,oracle.checked,oracle.worst.l2);
    return !ok;
}
