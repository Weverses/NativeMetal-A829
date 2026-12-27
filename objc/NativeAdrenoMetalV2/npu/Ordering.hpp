// SPDX-License-Identifier: MIT
#pragma once
#include "EntryPoints.hpp"
#include <mutex>

namespace nm_npu {
static __weak id<MTLDevice> selectedDevice;
static Class queueClass;
static std::mutex submissionLock;
static NSHashTable *submitted;

// Observe submission, not just the current queue. An empty command buffer
// doesn't fence unrelated queues, and can deadlock behind an unsignalled event.
// If any earlier buffer hasn't retired, leave ordering to Metal instead.
// Don't wait for it here either: a buffer committed meanwhile, for example by
// a completion handler, would overtake the graph. A failed buffer may be
// reported before its last segment retires, so it counts as outstanding.
static void tracking(id<MTLCommandBuffer> cb) {
    if (cb.device != selectedDevice) return;
    std::lock_guard guard(submissionLock);
    [submitted addObject:cb];
}
static bool idle() {
    NSArray *buffers;
    {
        std::lock_guard guard(submissionLock);
        buffers = submitted.allObjects;
    }
    for (id<MTLCommandBuffer> cb in buffers)
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
    if (buffers.count) {
        std::lock_guard guard(submissionLock);
        for (id cb in buffers) [submitted removeObject:cb];
    }
    return true;
}
static void observeSubmissions(Class bufferClass) {
    submitted = [NSHashTable hashTableWithOptions:NSPointerFunctionsWeakMemory | NSPointerFunctionsObjectPointerPersonality];
    auto observe = [](IMP p, SEL s) {
        return ^(id cb) {
            tracking(cb);
            using Fn = void (*)(id,SEL);
            (Fn(p))(cb,s);
        };
    };
    hook(bufferClass,"enqueue",observe);
#if OPD_NPU_SIMULATOR
    hook(bufferClass,"commit",observe);
    hook(bufferClass,"commitAndWaitUntilSubmitted",[](IMP p, SEL s) {
        return ^BOOL(id cb) {
            tracking(cb);
            using Fn = BOOL (*)(id,SEL);
            return Fn(p)(cb,s);
        };
    });
#endif
}
} // namespace nm_npu
