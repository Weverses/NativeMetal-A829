// SPDX-License-Identifier: MIT
// Based on the single-producer idea in sqlsec/Snapdragon-Hackintosh
// X1ESurfaceFence.hpp (see LICENSE.sqlsec).
#pragma once

#include <atomic>
#include <cstdint>
#include <os/os_sync_wait_on_address.h>
#include <time.h>
#include "NativeMetalV2FFI.h"

namespace nm {

// One command buffer, one immutable final GPU fence. A waiter must not depend
// on Metal callbacks: a scheduled handler may itself be waiting for this fence.
class SurfaceTailWait {
    enum : uint32_t { Idle, Running, Contended, Retired, Failed };
    std::atomic<uint32_t> state_{Idle};

public:
    template<class Wait>
    int32_t wait(uint64_t budget, Wait waitFence) {
        if (!budget) return waitFence(0); // A poll never takes ownership.
        uint32_t state = Idle;
        if (state_.compare_exchange_strong(state, Running, std::memory_order_acq_rel)) {
            const int32_t rc = waitFence(budget);
            const uint32_t result = rc == NM_V2_OK ? Retired : Failed;
            if (state_.exchange(result, std::memory_order_acq_rel) == Contended)
                os_sync_wake_by_address_all(&state_, sizeof(state_), OS_SYNC_WAKE_BY_ADDRESS_NONE);
            return rc;
        }

        if (state == Running &&
            state_.compare_exchange_strong(state, Contended, std::memory_order_acq_rel))
            state = Contended;
        if (state == Contended) {
            const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            // Compare-and-sleep closes the race with retirement. If interrupted
            // or the first waiter failed, use only our own remaining budget.
            os_sync_wait_on_address_with_timeout(&state_, Contended, sizeof(state_),
                OS_SYNC_WAIT_ON_ADDRESS_NONE, OS_CLOCK_MACH_ABSOLUTE_TIME, budget);
            state = state_.load(std::memory_order_acquire);
            const uint64_t elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
            if (elapsed >= budget) return NM_V2_ERR_TIMEOUT;
            budget -= elapsed;
        }
        return state == Retired ? NM_V2_OK : waitFence(budget);
    }
};

} // namespace nm
