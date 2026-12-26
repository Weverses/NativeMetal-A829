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
    uint64_t generation = 1, retry = 0;
    bool simulated = false;

    static Session &shared() {
        static Session *session = new Session();
        return *session;
    }
    int connect() {
        if (client) return 0;
        if (now() < retry) return EPIPE;
        int e = opd_npu_client_open(&client);
        if (e) return e;
        opd_npu_client_info info{};
        e = opd_npu_client_get_info(client,&info);
        if (!e && (info.abi != OPD_NPU_CLIENT_ABI || info.module_abi != OPD_NPU_ABI_VERSION)
            && info.state == OPD_NPU_READY) e = ENOTSUP;
        if (!e && info.state != OPD_NPU_READY) e = info.state == OPD_NPU_FAILED ? EPIPE : EAGAIN;
        if (e) { opd_npu_client_close(client); client = nullptr; }
        simulated = info.simulated;
        return e;
    }
    void fail(int e) {
        if (e != EPIPE && e != ETIMEDOUT) return;
        if (client) opd_npu_client_close(client);
        client = nullptr;
        ++generation;
        if (e == EPIPE && now() >= retry) retry = now() + 30000000000ULL;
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
