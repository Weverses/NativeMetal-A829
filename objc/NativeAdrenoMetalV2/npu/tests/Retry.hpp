// SPDX-License-Identifier: MIT
#pragma once

// Only the checker waits. An ordinary application always receives the
// current GPU result on EAGAIN, without a retry or a delay.
struct RetryWindow {
    unsigned count = 0;
    uint64_t deadline = 0;
    bool wait(const char *label, int completed) {
        ++count;
        uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        if (!deadline) deadline = now + 5*NSEC_PER_SEC;
        if (now < deadline) usleep(std::min<uint64_t>(100000,(deadline-now)/1000));
        if (clock_gettime_nsec_np(CLOCK_MONOTONIC) < deadline) return true;
        printf("FAIL %s reason=EAGAIN eagain=%u samples=%d timeout_ms=5000\n",label,count,completed);
        return false;
    }
    bool advance(const char *label, const NMNPUDecision &d, int &completed) {
        if (!strcmp(d.reason,"EAGAIN")) return wait(label,completed);
        deadline = 0;
        ++completed;
        return true;
    }
};
