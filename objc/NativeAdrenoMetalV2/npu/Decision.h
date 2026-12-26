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

// Kept separate so the original by-value decision ABI is unchanged.
struct NMNPUTimings {
    double convert_us, submit_us, dsp_us, wake_us, convert_back_us;
};
struct NMNPUProfile {
    NMNPUTimings warm;
    uint32_t arena_bytes, vtcm_bytes, weight_bytes, scratch_bytes;
    uint64_t input_range, input_nonfinite, output_nonfinite, growth_checks, submissions;
};
