// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import <Metal/Metal.h>

// Private OPD2515 diagnostic. The on-wire shape is the gen8 88-byte sample,
// but only the timer and the first event are available on this board.
struct NMV2A829CounterSample {
    uint64_t timestamp;
    uint64_t cpAlwaysCount;
    uint64_t unavailable[9];  // UINT64_MAX, not zero activity
};
static_assert(sizeof(NMV2A829CounterSample) == 88);

@protocol NMV2A829CounterSampling <NSObject>
// Call between encoders, on the encoding thread, with NM_A829_PERF_COUNTERS=1.
// A nil result means no sample was encoded. Read only after successful completion.
- (nullable id<MTLBuffer>)nm_sampleA829Counters;
@end
