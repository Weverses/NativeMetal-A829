// SPDX-License-Identifier: MIT
#pragma once
#include "Graph.hpp"
#include <time.h>

namespace nm_npu {
inline uint64_t now() { return clock_gettime_nsec_np(CLOCK_MONOTONIC); }

// The client owns the mappings. A broken session invalidates all of them at
// once, including those of other graphs. Never touch a stale generation.
struct Session {
    std::mutex mutex;
    opd_npu_client *client = nullptr;
    std::atomic<uint64_t> generation{1};
    uint64_t retry = 0, nextInfo = 0;
    bool ready = false, simulated = false;

    static Session &shared() {
        static Session *session = new Session();
        return *session;
    }
    int connect() {
        if (ready) return 0;
        if (now() < retry) return EPIPE;
        if (!client) {
            if (int e = opd_npu_client_open(&client)) return fail(e);
        }
        // Opening the session requests power-up. Keep that demand alive
        // while the module starts or a thermal/power pause is in effect.
        if (now() < nextInfo) return EAGAIN;
        opd_npu_client_info info{};
        int e = opd_npu_client_get_info(client,&info);
        nextInfo = now() + 100 * NSEC_PER_MSEC;
        if (e) return fail(e);
        simulated = info.simulated;
        if (info.state == OPD_NPU_STARTING || info.state == OPD_NPU_PAUSED) return EAGAIN;
        if (info.state != OPD_NPU_READY) return fail(EPIPE);
        if (info.abi != OPD_NPU_CLIENT_ABI || info.module_abi != OPD_NPU_ABI_VERSION) {
            disconnect();
            return ENOTSUP;
        }
        ready = true;
        return 0;
    }
    void disconnect() {
        if (client) opd_npu_client_close(client);
        client = nullptr;
        ready = simulated = false;
        nextInfo = 0;
        ++generation;
    }
    int fail(int e) {
        // A loaded graph may discover a pause at RUN. Recheck INFO on
        // the same session; its handles and mappings are still valid.
        if (e == EAGAIN) ready = false;
        if (e == EPIPE || e == ETIMEDOUT) {
            disconnect();
            if (e == EPIPE) retry = now() + 30 * NSEC_PER_SEC;
        }
        return e;
    }
};

struct Loaded {
    opd_npu_region region{};
    uint32_t handle = 0;
    uint64_t generation = 0;
    Loaded() = default;
    Loaded(const Loaded &) = delete;
    ~Loaded() { release(); }
    void release() {
        if (!generation) return;
        auto &session = Session::shared();
        std::lock_guard guard(session.mutex);
        if (generation == session.generation && session.client) {
            if (handle) opd_npu_client_unload(session.client,handle);
            if (region.ptr) opd_npu_client_free(session.client,&region);
        }
        generation = 0;
        handle = 0;
        region = {};
    }
    void *address(const Slot &s) const { return static_cast<uint8_t *>(region.ptr) + s.offset; }
    int load(Session &session, Plan &p) {
        if (generation != session.generation) {
            handle = 0; region = {}; generation = session.generation;
        }
        if (handle) return 0;
        if (p.arena > maxBytes) return ENOTSUP;
        if (!region.ptr) {
            int e = opd_npu_client_alloc(session.client,p.arena,&region);
            if (e) return e;
            if (!p.weights.empty()) memcpy(region.ptr,p.weights.data(),p.weights.size());
        }
        for (auto &span : p.spans) span.region = region.id;
        return opd_npu_client_load(session.client,p.wire.data(),p.wire.size(),p.spans.data(),p.nin,uint32_t(p.outputs.size()),&handle);
    }
};
} // namespace nm_npu
