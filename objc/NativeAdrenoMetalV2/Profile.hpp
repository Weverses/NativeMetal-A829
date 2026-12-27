// SPDX-License-Identifier: MIT
#pragma once

#include "NativeMetalV2FFI.h"
#include "native_metal/resource_contract.h"
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

namespace nm::profile {

// NMPROF1, little endian. Keep GPU ticks raw: the CP and uptime epochs
// need not agree. See tools/nm-profile/report.py for the clock fit.
struct Header {
    char magic[8] = "NMPROF1";
    uint64_t hz = 19200000;
    uint64_t uptime = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t unixNs = clock_gettime_nsec_np(CLOCK_REALTIME);
};
enum Status : uint32_t { Sampled, Empty, Missing, Failed, Dropped };
struct Record {
    uint64_t cb, commit, submit, start, end, complete;
    uint32_t dispatches, draws, blits, barriers;
    Status status;
    uint32_t parts; // same cb/commit/complete for each GPU batch of a split CB
};
static_assert(sizeof(Header) == 32 && sizeof(Record) == 72);

// Process-wide writer. Swap pages under the producer lock; never hold it
// during a write. A full page drops samples rather than stalling Metal.
class Writer {
    static constexpr size_t Capacity = 8192;
    Record pages[2][Capacity];
    size_t page = 0, used = 0;
    uint64_t lost = 0;
    std::mutex lock;
    std::condition_variable wake;
    pthread_t thread;
    int fd = -1;
    bool stopping = false;

    bool writeAll(const void *data, size_t size) {
        auto p = static_cast<const char *>(data);
        while (size) {
            ssize_t n = write(fd, p, size);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                std::perror("NM_PROFILE write");
                return false;
            }
            size -= n;
            p += n;
        }
        return true;
    }

    void drain() {
        pthread_setname_np("NativeMetal profile");
        Header header;
        if (!writeAll(&header, sizeof(header))) return;
        std::unique_lock guard(lock);
        for (;;) {
            wake.wait_for(guard, std::chrono::milliseconds(20),
                          [&] { return stopping || used >= Capacity / 2; });
            const bool done = stopping;
            auto data = pages[page];
            const size_t count = used;
            const uint64_t dropped = lost;
            page ^= 1;
            used = lost = 0;
            guard.unlock();
            if (!writeAll(data, count * sizeof(Record))) return;
            if (dropped) {
                Record marker{};
                marker.status = Dropped;
                marker.cb = dropped;
                if (!writeAll(&marker, sizeof(marker))) return;
            }
            if (done) return;
            guard.lock();
        }
    }

    void stop() {
        {
            std::lock_guard guard(lock);
            stopping = true;
        }
        wake.notify_one();
        pthread_join(thread, nullptr);
        close(fd);
    }

public:
    static Writer *openOnce(const char *path) {
        // May outlive the device and its completion queue. Drain at normal
        // process exit, even when the application never releases its device.
        static Writer *const instance = [path]() -> Writer * {
            auto w = std::unique_ptr<Writer>(new (std::nothrow) Writer);
            if (!w) return nullptr;
            w->fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (w->fd < 0) {
                std::perror("NM_PROFILE (use a new file)");
                return nullptr;
            }
            int rc = pthread_create(&w->thread, nullptr, [](void *arg) -> void * {
                static_cast<Writer *>(arg)->drain();
                return nullptr;
            }, w.get());
            if (rc) {
                std::fprintf(stderr, "NM_PROFILE writer: %s\n", std::strerror(rc));
                close(w->fd);
                return nullptr;
            }
            std::atexit([] { instance->stop(); });
            return w.release();
        }();
        return instance;
    }

    void push(const Record &r) {
        std::lock_guard guard(lock);
        if (used == Capacity) {
            ++lost;
            return;
        }
        pages[page][used++] = r;
        if (used == Capacity / 2) wake.notify_one();
    }
    void drop() {
        std::lock_guard guard(lock);
        ++lost;
    }
};

struct Slot {
    NmV2BatchProfile request;
    Slot *next;
    uint32_t parts;
};

// The Rust device owns one coherent BO for its lifetime. A CB owns the
// corresponding slots from submission through retirement, across all queues.
class Sampler {
    static constexpr size_t Capacity = 4096;
    struct Pair { uint64_t start, end; };
    NmV2ResourceInfo bo{};
    Slot slots[Capacity];
    Slot *free = nullptr;
    std::mutex lock;
    Writer *writer;

public:
    static std::unique_ptr<Sampler> create(NmV2Device *dev, const NmV2DeviceInfo &info) {
        const char *path = std::getenv("NM_PROFILE");
        if (!path || !*path || info.chip_id != NM_ADRENO829_CHIP_ID) return nullptr;
        auto s = std::unique_ptr<Sampler>(new (std::nothrow) Sampler);
        if (!s || !(s->writer = Writer::openOnce(path))) return nullptr;
        constexpr uint32_t bytes = Capacity * sizeof(Pair);
        if (nm_v2_resource_alloc(dev, NM_RES_BUFFER, bytes, 4096, NM_FMT_NONE, bytes, 1, bytes, 0,
                                 &s->bo) != NM_V2_OK || !s->bo.cpu_ptr ||
            s->bo.coherency_mode != NM_COHERENCY_OWNED_COHERENT) {
            std::fprintf(stderr, "NM_PROFILE: coherent timestamp buffer unavailable\n");
            return nullptr;
        }
        for (auto &slot : s->slots) {
            slot.next = s->free;
            s->free = &slot;
        }
        return s;
    }

    NmV2BatchProfile *begin(Slot *&head) {
        Slot *slot;
        {
            std::lock_guard guard(lock);
            slot = free;
            if (slot) free = slot->next;
        }
        if (!slot) {
            writer->drop();
            return nullptr;
        }
        const size_t index = slot - slots;
        static_cast<Pair *>(bo.cpu_ptr)[index] = {};
        slot->request = {bo.token_id, bo.token_generation, bo.token_kind, bo.token_flags, index * sizeof(Pair)};
        slot->parts = head ? head->parts + 1 : 1;
        slot->next = head;
        head = slot;
        return &slot->request;
    }

    void complete(Slot *head, uint64_t cb, uint64_t commit, uint64_t finish, bool success, bool retired) {
        if (!head) {
            writer->push({cb, commit, 0, 0, 0, finish, 0, 0, 0, 0, success ? Empty : Failed, 1});
            return;
        }
        Slot *last = nullptr;
        for (Slot *s = head; s; s = s->next) {
            const auto &p = s->request;
            Pair pair{};
            if (retired && success && p.submit_ns)
                pair = static_cast<const Pair *>(bo.cpu_ptr)[s - slots];
            Status status = !success || !retired ? Failed : !p.submit_ns ? Empty :
                            pair.start && pair.end ? Sampled : Missing;
            writer->push({cb, commit, p.submit_ns, pair.start, pair.end, finish,
                          p.dispatches, p.draws, p.blits, p.barriers, status, head->parts});
            last = s;
        }
        if (retired) {
            std::lock_guard guard(lock);
            last->next = free;
            free = head;
        } // Never read or recycle a slot still owned by a timed-out GPU.
    }
};

} // namespace nm::profile
