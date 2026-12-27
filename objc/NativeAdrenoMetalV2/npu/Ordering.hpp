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
        if (cb.status < MTLCommandBufferStatusCompleted) return false;
    if (buffers.count) {
        std::lock_guard guard(submissionLock);
        for (id cb in buffers) [submitted removeObject:cb];
    }
    return true;
}
// Work committed earlier to the graph's own queue precedes the graph in any
// case. Wait for it here, as Metal would. Another queue has no such order, and
// a buffer that is only enqueued may never be committed: leave those to Metal.
static bool settle(id<MTLCommandQueue> queue) {
    NSArray *buffers;
    {
        std::lock_guard guard(submissionLock);
        buffers = submitted.allObjects;
    }
    NSMutableArray<id<MTLCommandBuffer>> *open = [NSMutableArray array];
    for (id<MTLCommandBuffer> cb in buffers) {
        auto status = cb.status;
        if (status >= MTLCommandBufferStatusCompleted) continue;
        if (cb.commandQueue != queue || status < MTLCommandBufferStatusCommitted) return false;
        [open addObject:cb];
    }
    for (id<MTLCommandBuffer> cb in open) [cb waitUntilCompleted];
    return idle();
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
