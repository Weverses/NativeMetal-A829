// SPDX-License-Identifier: MIT
#pragma once

#include "NativeMetalV2FFI.h"
#include "native_metal/resource_contract.h"
#include "../../cpp/air-to-nir/include/air_to_nir/air_to_nir_cabi.h"
#include <array>
#include <map>
#include <sys/stat.h>
#include <vector>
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

// NMPROF2 frames: [kind, payload size] plus either one pipeline and
// its UTF-8 name, or a level 1 batch and its ordered dispatch array.
struct Frame { uint32_t kind, bytes; };
struct Pipeline { uint64_t id; NmAirProfile facts; };
struct Dispatch {
    uint64_t pipeline, start, end;
    uint32_t grid[3], group[3]; // threads for direct, GPU group counts for indirect
    uint32_t indirect, reserved;
};
using Dispatches = std::vector<Dispatch>;
static_assert(sizeof(Pipeline) == 72 && sizeof(Dispatch) == 56);

// Process-wide writer. Swap pages under the producer lock; never hold it
// during a write. A full page drops samples rather than stalling Metal.
class Writer {
    size_t capacity;
    std::unique_ptr<uint8_t[]> pages[2];
    std::mutex pipelineLock;
    std::map<std::array<uint8_t, 16>, uint64_t> pipelines;
    int disasmDir = -1;
    size_t page = 0, used = 0;
    uint64_t lost = 0;
    std::mutex lock;
    std::condition_variable wake;
    pthread_t thread;
    int fd = -1;
    bool stopping = false;

    static bool writeAll(int fd, const void *data, size_t size) {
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
        if (exact) header.magic[6] = '2';
        if (!writeAll(fd, &header, sizeof(header))) return;
        std::unique_lock guard(lock);
        for (;;) {
            wake.wait_for(guard, std::chrono::milliseconds(20),
                          [&] { return stopping || used >= capacity / 2; });
            const bool done = stopping;
            auto data = pages[page].get();
            const size_t count = used;
            const uint64_t dropped = lost;
            page ^= 1;
            used = lost = 0;
            guard.unlock();
            if (!writeAll(fd, data, count)) return;
            if (dropped) {
                Record marker{};
                marker.status = Dropped;
                marker.cb = dropped;
                Frame frame{1, sizeof(marker)};
                if (exact && !writeAll(fd, &frame, sizeof(frame))) return;
                if (!writeAll(fd, &marker, sizeof(marker))) return;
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
        if (disasmDir >= 0) close(disasmDir);
    }

    void enqueue(uint32_t kind, const void *base, size_t bytes, const void *extra, size_t length) {
        std::lock_guard guard(lock);
        const size_t total = (exact ? sizeof(Frame) : 0) + bytes + length;
        if (total > capacity - used) {
            ++lost;
            return;
        }
        auto dst = pages[page].get() + used;
        if (exact) {
            Frame frame{kind, uint32_t(bytes + length)};
            std::memcpy(dst, &frame, sizeof(frame));
            dst += sizeof(frame);
        }
        std::memcpy(dst, base, bytes);
        if (length) std::memcpy(dst + bytes, extra, length);
        if (used < capacity / 2 && used + total >= capacity / 2) wake.notify_one();
        used += total;
    }

public:
    bool exact = false;
    bool disassemble() const { return disasmDir >= 0; }
    static Writer *openOnce(const char *path) {
        // May outlive the device and its completion queue. Drain at normal
        // process exit, even when the application never releases its device.
        static Writer *const instance = [path]() -> Writer * {
            auto w = std::unique_ptr<Writer>(new (std::nothrow) Writer);
            if (!w) return nullptr;
            const char *level = std::getenv("NM_PROFILE_LEVEL");
            w->exact = level && !std::strcmp(level, "2");
            w->capacity = w->exact ? 4 * 1024 * 1024 : 8192 * sizeof(Record);
            for (auto &data : w->pages) {
                data.reset(new (std::nothrow) uint8_t[w->capacity]);
                if (!data) return nullptr;
            }
            w->fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (w->fd < 0) {
                std::perror("NM_PROFILE (use a new file)");
                return nullptr;
            }
            const char *dir = std::getenv("NM_PROFILE_DISASM");
            if (w->exact && dir && *dir) {
                if (mkdir(dir, 0700) == 0 || errno == EEXIST)
                    w->disasmDir = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
                if (w->disasmDir < 0) std::perror("NM_PROFILE_DISASM");
            }
            int rc = pthread_create(&w->thread, nullptr, [](void *arg) -> void * {
                static_cast<Writer *>(arg)->drain();
                return nullptr;
            }, w.get());
            if (rc) {
                std::fprintf(stderr, "NM_PROFILE writer: %s\n", std::strerror(rc));
                close(w->fd);
                if (w->disasmDir >= 0) close(w->disasmDir);
                return nullptr;
            }
            std::atexit([] { instance->stop(); });
            return w.release();
        }();
        return instance;
    }

    // The existing PSO key distinguishes specializations and survives cache eviction.
    uint64_t pipeline(const uint8_t digest[16], const char *name, const NmAirProfile &facts,
                      const char *disasm, size_t size) {
        std::array<uint8_t, 16> key;
        std::memcpy(key.data(), digest, key.size());
        uint64_t id;
        {
            std::lock_guard guard(pipelineLock);
            auto [it, added] = pipelines.emplace(key, pipelines.size() + 1);
            id = it->second;
            if (!added) return id;
            Pipeline p{id, facts};
            if (!name || !*name) name = "<unnamed>";
            enqueue(2, &p, sizeof(p), name, std::strlen(name));
        }
        if (disassemble()) {
            char file[48];
            std::snprintf(file, sizeof(file), "p%06llu.ir3", (unsigned long long)id);
            if (disasm && size) {
                int out = openat(disasmDir, file, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                if (out < 0) std::perror(file);
                else {
                    writeAll(out, disasm, size);
                    close(out);
                }
            } else {
                std::fprintf(stderr, "NM_PROFILE_DISASM: no IR3 for %s (%s)\n", file, name);
            }
        }
        return id;
    }

    void push(const Record &r, const Dispatches *steps = nullptr) {
        enqueue(1, &r, sizeof(r), steps ? steps->data() : nullptr, steps ? steps->size() * sizeof(Dispatch) : 0);
    }
    void drop() {
        std::lock_guard guard(lock);
        ++lost;
    }
};

struct ExactSlot {
    NmV2ResourceInfo bo{};
    std::unique_ptr<Dispatches> steps;
};

struct Slot {
    std::unique_ptr<ExactSlot> detail;
    NmV2BatchProfile request;
    Slot *next;
    uint32_t parts;
};

// The Rust device owns one coherent BO for its lifetime. A CB owns the
// corresponding slots from submission through retirement, across all queues.
class Sampler {
    static constexpr size_t Capacity = 4096;
    struct Pair { uint64_t start, end; };
    struct GpuDispatch { Pair ticks; uint32_t groups[3], reserved; };
    static_assert(sizeof(GpuDispatch) == 32);
    NmV2ResourceInfo bo{};
    Slot slots[Capacity];
    Slot *free = nullptr;
    std::mutex lock;
    NmV2Device *device;
    // Allocate only for active exact batches. Reuse the same scratch on the
    // next retired slot, growing it when a longer command buffer arrives.
    bool prepare(ExactSlot &x, size_t count) {
        const uint64_t bytes = sizeof(Pair) + count * sizeof(GpuDispatch);
        if (bytes > UINT32_MAX) return false;
        if (x.bo.size_bytes < bytes) {
            NmV2ResourceInfo fresh{};
            if (nm_v2_resource_alloc(device, NM_RES_BUFFER, bytes, 4096, NM_FMT_NONE,
                                     bytes, 1, bytes, 0, &fresh) != NM_V2_OK) return false;
            if (x.bo.token_id)
                nm_v2_resource_destroy(device, x.bo.token_id, x.bo.token_generation, x.bo.token_kind, x.bo.token_flags);
            x.bo = fresh;
        }
        if (!x.bo.cpu_ptr || x.bo.coherency_mode != NM_COHERENCY_OWNED_COHERENT) return false;
        std::memset(x.bo.cpu_ptr, 0, bytes);
        return true;
    }

public:
    Writer *writer;
    static std::unique_ptr<Sampler> create(NmV2Device *dev, const NmV2DeviceInfo &info) {
        const char *path = std::getenv("NM_PROFILE");
        if (!path || !*path || info.chip_id != NM_ADRENO829_CHIP_ID) return nullptr;
        auto s = std::unique_ptr<Sampler>(new (std::nothrow) Sampler);
        if (!s || !(s->writer = Writer::openOnce(path))) return nullptr;
        s->device = dev;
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

    NmV2BatchProfile *begin(Slot *&head, std::unique_ptr<Dispatches> steps = {}) {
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
        if (steps) {
            if (!slot->detail) slot->detail = std::make_unique<ExactSlot>();
            auto &x = *slot->detail;
            if (!prepare(x, steps->size())) {
                writer->drop();
                std::lock_guard guard(lock);
                slot->next = free;
                free = slot;
                return nullptr;
            }
            x.steps = std::move(steps);
            slot->request = {x.bo.token_id, x.bo.token_generation, x.bo.token_kind, x.bo.token_flags, 0};
            slot->request.exact_count = uint32_t(x.steps->size());
        } else {
            const size_t index = slot - slots;
            static_cast<Pair *>(bo.cpu_ptr)[index] = {};
            slot->request = {bo.token_id, bo.token_generation, bo.token_kind, bo.token_flags, index * sizeof(Pair)};
        }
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
            auto *steps = s->detail ? s->detail->steps.get() : nullptr;
            if (retired && success && p.submit_ns) {
                if (steps) {
                    auto *base = static_cast<const uint8_t *>(s->detail->bo.cpu_ptr);
                    std::memcpy(&pair, base, sizeof(pair));
                    base += sizeof(pair);
                    for (auto &step : *steps) {
                        GpuDispatch sample;
                        std::memcpy(&sample, base, sizeof(sample));
                        base += sizeof(sample);
                        step.start = sample.ticks.start;
                        step.end = sample.ticks.end;
                        if (step.indirect) std::memcpy(step.grid, sample.groups, sizeof(step.grid));
                    }
                } else {
                    pair = static_cast<const Pair *>(bo.cpu_ptr)[s - slots];
                }
            }
            Status status = !success || !retired ? Failed : !p.submit_ns ? Empty :
                            pair.start && pair.end ? Sampled : Missing;
            writer->push({cb, commit, p.submit_ns, pair.start, pair.end, finish,
                          p.dispatches, p.draws, p.blits, p.barriers, status, head->parts}, steps);
            if (steps) s->detail->steps.reset();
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
