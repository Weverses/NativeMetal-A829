// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
// Last synchronous decision on the calling thread. Times are wall microseconds.
struct NMNPUDecision {
    uint64_t graph, calls;
    uint32_t operators, simulated, compared, used, eligible;
    double cosine, l2, gpu_us, npu_us;
    char reason[80];
};
