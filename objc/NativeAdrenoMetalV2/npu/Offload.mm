// SPDX-License-Identifier: MIT
#import <uuid/uuid.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "Offload.hpp"
#include "Decision.h"
#include "Capture.hpp"
#include "Ordering.hpp"
#include "Compiler.hpp"
#include "Session.hpp"
#include "Matrix.hpp"
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <unistd.h>

namespace nm_npu {
static bool stats, allowFP32;
static thread_local NMNPUDecision last;
static thread_local NMNPUProfile lastProfile;
static thread_local NMNPUSample lastSample;
static char routesKey;
static std::atomic<uint64_t> deferred[4]{};

// Only caller-supplied destinations and matrices use private staging.
// A returned tensor (or its NDArray or userBuffer) may outlive the graph:
// let Metal retire those buffers rather than ever writing them again.
struct PrivateOutputs {
    static constexpr size_t limit = 16u << 20;
    inline static std::atomic<size_t> retained{0};
    id<MTLBuffer> buffers[15]{};
    size_t bytes = 0;

    void keep(size_t i, id<MTLBuffer> buffer) {
        size_t n = buffer.length;
        if (n > limit-bytes) return;
        // Execution is serialized by Session; destruction can race it.
        if (retained.load() + n > 2*limit) return;
        retained += n;
        bytes += n;
        buffers[i] = buffer;
    }
    void clear() {
        if (!bytes) return;
        for (auto &b : buffers) b = nil;
        retained -= bytes;
        bytes = 0;
    }
    ~PrivateOutputs() { clear(); }
};

struct Route {
    std::vector<Key> signature;
    Plan plan;
    Loaded loaded;
    NMNPUDecision decision{};
    NMNPUProfile profile{};
    NMNPUSample sample{};
    PrivateOutputs staging;
    struct Range {
        double high = 0, low = INFINITY;
        bool zero = false;
        void observe(double peak) {
            high = std::max(high,peak);
            if (peak) low = std::min(low,peak);
            zero = peak == 0;
        }
    };
    std::array<Range,15> ranges{};
    std::array<NMNPUTimings,3> parts{};
    std::vector<uint8_t> timingBytes;
    std::array<double,3> gpu{}, npu{};
    unsigned samples = 0;
    uint64_t generation = 0, age = 0;
    bool rejected = false, due = false;
    id<MTLCommandQueue> timingQueue = nil;
    MatrixView timingOutput;
    void finishTiming() {
        std::vector<uint8_t>().swap(timingBytes);
        timingQueue = nil;
        timingOutput = {};
    }
    void reject() {
        rejected = true;
        loaded.release();
        staging.clear();
        finishTiming();
        decision.eligible = 0;
        std::vector<uint8_t>().swap(plan.weights);
        std::vector<uint8_t>().swap(plan.wire);
    }
    void beginCall() {
        auto current = Session::shared().generation.load();
        if (current != generation) {
            generation = current;
            staging.clear();
            if (rejected && !strcmp(decision.reason,"slower")) {
                plan = {};
                rejected = false;
            }
            age = samples = 0;
            ranges = {};
            profile.warm = {};
            decision.eligible = 0;
            decision.gpu_us = decision.npu_us = decision.cosine = decision.l2 = 0;
            finishTiming();
        }
        ++age;
        due |= samples < 4 || age == 5 || (age >= 8 && age <= 512 && std::has_single_bit(age)) ||
               (age-1)%1000 == 0;
    }
};
} // namespace nm_npu

@interface NMNPURoutes : NSObject {
@public
    std::mutex mutex;
    std::vector<std::unique_ptr<nm_npu::Route>> entries;
    uint64_t graph;
}
@end
@implementation NMNPURoutes
@end

namespace nm_npu {
static NMNPURoutes *routes(id graph) {
    static std::mutex creation;
    std::lock_guard guard(creation);
    NMNPURoutes *r = objc_getAssociatedObject(graph,&routesKey);
    if (!r) {
        r = [NMNPURoutes new];
        r->graph = serial++;
        objc_setAssociatedObject(graph,&routesKey,r,OBJC_ASSOCIATION_RETAIN);
    }
    return r;
}
static bool enabled() {
    const char *env = getenv("NM_NPU_OFFLOAD");
    if (env && strcmp(env,"1")) return false;
    constexpr auto prefs = "/Library/Preferences/org.opd2515.npu.plist";
    if (!env && access(prefs,R_OK)) return false;
    const char *name = getprogname();
    if (!name || !*name) return false;
    for (auto ui : {"WindowServer","Dock","Finder","loginwindow","ControlCenter","NotificationCenter",
                    "SystemUIServer","Spotlight","WallpaperAgent","WindowManager","System Settings",
                    "CoreServicesUIAgent","SecurityAgent","TextInputMenuAgent","ScreenSaverEngine"})
        if (!strcmp(name,ui)) return false;
    char path[PATH_MAX];
    uint32_t size = sizeof path;
    if (_NSGetExecutablePath(path,&size) || !strncmp(path,"/System/",8) || !strncmp(path,"/usr/",5) ||
        !strncmp(path,"/Library/Apple/",15) || !strncmp(path,"/Applications/Utilities/",24)) return false;
    const char *fp = getenv("NM_NPU_FP32");
    NSDictionary *plist = nil;
    if (!env || !fp) plist = [NSDictionary dictionaryWithContentsOfURL:[NSURL fileURLWithPath:@(prefs)] error:nil];
    auto listed = [&](NSString *key) {
        id list = plist[key];
        return [list isKindOfClass:NSArray.class] && [list containsObject:@(name)];
    };
    if (!env && !listed(@"EnabledProcesses")) return false;
    allowFP32 = fp ? !strcmp(fp,"1") : listed(@"ReducedPrecisionProcesses");
    return true;
}
static void report(NMNPUDecision &d, const char *reason, const Route *route = nullptr) {
    const Plan *p = route ? &route->plan : nullptr;
    lastProfile = route ? route->profile : NMNPUProfile{};
    lastSample = route ? route->sample : NMNPUSample{};
    if (reason != d.reason) strlcpy(d.reason,reason,sizeof d.reason);
    last = d;
    if (!stats) return;
    std::string sizes, opcodes;
    if (p) {
        auto dimensions = [&](const std::vector<Slot> &slots) {
            for (auto &s : slots) {
                sizes += "[";
                for (auto dim : s.shape) {
                    if (sizes.back() != '[') sizes += "x";
                    sizes += std::to_string(dim);
                }
                sizes += "]";
            }
        };
        dimensions(p->inputs);
        sizes += "->";
        dimensions(p->outputs);
        opcodes = p->opcodes;
    }
    fprintf(stderr,"NM_NPU graph=%llu call=%llu ops=%u opcodes=%s sizes=%s cosine=%.8f L2=%.8g gpu_us=%.2f npu_us=%.2f route=%s reason=%s sim=%u "
                   "input_range=%llu input_nonfinite=%llu output_nonfinite=%llu growth_checks=%llu\n",
            d.graph,d.calls,d.operators,opcodes.c_str(),sizes.c_str(),d.cosine,d.l2,d.gpu_us,d.npu_us,
            d.used ? "NPU" : "GPU",d.reason,d.simulated,lastProfile.input_range,lastProfile.input_nonfinite,
            lastProfile.output_nonfinite,lastProfile.growth_checks);
}
static const char *failure(int e) {
    switch (e) {
        case EAGAIN: return "EAGAIN";
        case EPIPE: return "EPIPE";
        case ETIMEDOUT: return "ETIMEDOUT";
        case EIO: return "EIO";
        case ENOTSUP: return "ENOTSUP";
        case ENOMEM: return "ENOMEM";
        default: return "invalid";
    }
}
static bool describe(const std::shared_ptr<const Node> &node, Graph &g, std::unordered_set<Key> &seen) {
    if (!node || seen.size() >= 2048) return false;
    auto k = node->op.out_tensor;
    if (!seen.insert(k).second) return true;
    for (const auto &parent : node->inputs) if (!describe(parent,g,seen)) return false;
    g.ops.push_back(node->op);
    if (node->constant) g.consts.emplace(k,node->constant);
    return true;
}
static id<MTLBuffer> dense(MPSGraphTensorData *td) {
    if (object_getClass(td) != objc_getClass("MPSGraphTensorData")) return nil;
    id<MTLBuffer> b = objc_getAssociatedObject(td,&bufferKey);
    if (!b || b.device != selectedDevice || b.storageMode != MTLStorageModeShared || !b.contents) return nil;
    return b;
}
struct Bindings {
    const MatrixJob *matrix = nullptr;
    id<MTLCommandBuffer> command = nil;
    NSArray<MPSGraphTensor *> *feeds = nil, *targets = nil;
    NSArray<MPSGraphTensorData *> *inputs = nil, *destinations = nil;
    std::vector<Key> signature;
    bool executable = false;

    bool prepare(const Call &c) {
        executable = c.kind == Kind::Executable;
        if (executable) {
            MPSGraphExecutable *e = c.receiver;
            if (!objc_getAssociatedObject(e,&executableKey)) return false;
            feeds = e.feedTensors; targets = e.targetTensors;
            inputs = c.feeds; destinations = c.results;
        } else {
            auto ordered = ^NSArray *(NSDictionary *dict) {
                return [dict.allKeys sortedArrayUsingComparator:^NSComparisonResult(id a,id b) {
                    auto x = captured(a), y = captured(b);
                    if (!x || !y) return NSOrderedSame;
                    return x->op.out_tensor < y->op.out_tensor ? NSOrderedAscending : NSOrderedDescending;
                }];
            };
            feeds = ordered(c.feeds);
            targets = c.targets ?: ordered(c.results);
            inputs = [c.feeds objectsForKeys:feeds notFoundMarker:NSNull.null];
            if (c.results) destinations = [c.results objectsForKeys:targets notFoundMarker:NSNull.null];
        }
        if (!feeds.count || !targets.count || feeds.count != inputs.count || feeds.count+targets.count > 15 ||
            (destinations && destinations.count != targets.count)) return false;
        signature = {feeds.count,targets.count,Key(destinations != nil)};
        std::vector<std::pair<uintptr_t,uintptr_t>> spans;
        for (unsigned side = 0; side < 2; ++side) {
            auto keys = side ? targets : feeds;
            auto data = side ? destinations : inputs;
            for (NSUInteger i = 0; i < keys.count; ++i) {
                auto n = captured(keys[i]);
                if (!n || (!side && n->op.kind != Op::Placeholder)) return false;
                signature.push_back(n->op.out_tensor);
                if (!data) continue;
                auto td = data[i];
                auto b = dense(td);
                if (!b || td.dataType != keys[i].dataType ||
                    (td.dataType != fp32 && td.dataType != fp16 && td.dataType != i32)) return false;
                auto sh = shapeOf(td.shape);
                size_t size = count(sh) * ((td.dataType & 255)/8);
                if (!size || b.length < size) return false;
                uintptr_t start = uintptr_t(b.contents);
                if (side) for (auto [a,z] : spans) if (a < start+size && start < z) return false;
                spans.emplace_back(start,start+size);
                signature.push_back(td.dataType);
                signature.push_back(sh.size());
                signature.insert(signature.end(),sh.begin(),sh.end());
            }
        }
        return true;
    }
    NSArray *results(id returned) const {
        if (matrix) return nil;
        if (destinations) return destinations;
        return executable ? returned : [returned objectsForKeys:targets notFoundMarker:NSNull.null];
    }
    bool build(Plan &p, NSArray<MPSGraphTensorData *> *results) const {
        if (matrix) return matrix->build(p,allowFP32);
        Graph g;
        std::unordered_set<Key> seen;
        if (results && results.count != targets.count) return false;
        for (NSUInteger i = 0; i < targets.count; ++i) {
            auto n = captured(targets[i]);
            if (!describe(n,g,seen)) return false;
            auto td = results[i];
            if (results && ![td isKindOfClass:objc_getClass("MPSGraphTensorData")]) return false;
            auto type = results ? td.dataType : targets[i].dataType;
            if (type != n->op.out_dtype || (type != fp32 && type != fp16 && type != i32)) return false;
            auto sh = shapeOf(results ? td.shape : targets[i].shape);
            if (!count(sh)) return false;
            p.outputs.push_back({n->op.out_tensor,sh,type});
        }
        for (NSUInteger i = 0; i < feeds.count; ++i) {
            auto key = captured(feeds[i])->op.out_tensor;
            if (!seen.count(key)) return false;
            p.inputs.push_back({key,shapeOf(inputs[i].shape),inputs[i].dataType});
        }
        try { return compile(g,p,allowFP32); }
        catch (const std::length_error &) { p.reason = "plan-too-large"; return false; }
    }
};

static NSArray *shapeArray(const Shape &shape) {
    NSMutableArray *dims = [NSMutableArray array];
    for (auto d : shape) [dims addObject:@(d)];
    return dims;
}
struct Trial {
    std::array<double,15> peak{};
    const char *shift = nullptr;
    const char *refusal = nullptr;
    NMNPUTimings time{};
};

static double pack(const Slot &slot, const void *src, void *dst) {
    if (slot.type == i32) return copyIndices((const int32_t *)src,(int32_t *)dst,slot.elements());
    if (slot.type == fp16) {
        uint16_t bits = unpack((const uint16_t *)src,(uint16_t *)dst,slot.elements());
        return std::bit_cast<__fp16>(bits);
    }
    size_t channels = slot.is_nchw_conv ? slot.shape.back() : 1;
    uint32_t bits = convert<true>((float *)src,(uint16_t *)dst,slot.elements()/channels,channels);
    return std::bit_cast<float>(bits);
}
static bool unpackFinite(const Slot &slot, void *dst, void *src) {
    if (slot.type == i32) {
        memcpy(dst,src,slot.bytes());
        return true;
    }
    size_t channels = slot.is_nchw_conv ? slot.shape.back() : 1;
    uint32_t bits = slot.type == fp16 ? unpack((const uint16_t *)src,(uint16_t *)dst,slot.elements()) :
        convert<false>((float *)dst,(uint16_t *)src,slot.elements()/channels,channels);
    return bits < 0x7c00u;
}
static int execute(Route &r, const Bindings &b, bool verify, Trial &trial, id __strong &result, NSArray *__strong &buffers) {
    auto &p = r.plan;
    auto &s = Session::shared();
    // The region and client are shared by all graphs. Honor RUN's busy
    // contract before packing instead of waiting behind another graph.
    std::unique_lock guard(s.mutex,std::try_to_lock);
    if (!guard) return EAGAIN;
    // Another graph may have disconnected while we ran the GPU reference.
    if (r.generation != s.generation) return EAGAIN;
    if (now() < s.retry) return EPIPE;
    if (s.client && !s.ready) {
        if (int e = s.connect()) return e;
    }
    if (p.arena > maxBytes) return ENOTSUP;
    // Before the first LOAD there is no shared memory yet. Stage only the
    // inputs, so an invalid cold call never connects or submits a plan.
    bool loaded = r.loaded.handle && r.loaded.generation == s.generation;
    std::vector<uint8_t> staging;
    auto begin = now();
    if (!loaded) staging.resize(p.outputs.front().offset-p.inputs.front().offset);
    for (size_t i = 0; i < p.inputs.size(); ++i) {
        auto &slot = p.inputs[i];
        void *dst = loaded ? r.loaded.address(slot) : staging.data()+(slot.offset-p.inputs.front().offset);
        if (b.matrix) {
            std::vector<float> data(slot.elements());
            b.matrix->views[i].read(data.data());
            trial.peak[i] = pack(slot,data.data(),dst);
        } else trial.peak[i] = pack(slot,dense(b.inputs[i]).contents,dst);
        if (!std::isfinite(trial.peak[i])) {
            ++r.profile.input_nonfinite;
            trial.refusal = "input-nonfinite";
            return 0;
        }
        if (slot.type == fp32 && trial.peak[i] > 65504) {
            ++r.profile.input_range;
            trial.refusal = "input-range";
            return 0;
        }
        if (r.samples >= 4) {
            const auto &range = r.ranges[i];
            double value = trial.peak[i];
            if ((value == 0) != range.zero) trial.shift = "input-zero-change";
            else if (value > 2*range.high) trial.shift = "input-growth";
            else if (value && value < range.low/8) trial.shift = "input-shrink";
            if (trial.shift) r.due = true;
        }
    }
    trial.time.convert_us = (now()-begin)/1000.;
    if (!loaded) {
        if (int e = s.connect()) return e;
        r.decision.simulated = s.simulated;
        if (int e = r.loaded.load(s,p)) return s.fail(e);
        memcpy(r.loaded.address(p.inputs.front()),staging.data(),staging.size());
    }
    opd_npu_run_stats run{};
    ++r.profile.submissions;
    // Large portable matrix products are CPU simulations. Keep the shorter
    // hardware deadline and the daemon's absolute 30 s limit.
    int e = opd_npu_client_run(s.client,r.loaded.handle,s.simulated ? 30000 : 2000,&run);
    if (e) return s.fail(e);
    trial.time.submit_us = run.submit_us;
    trial.time.dsp_us = run.dsp_us;
    trial.time.wake_us = run.wake_us;

    // Check all outputs as we unpack into private storage. Even a NaN in
    // the final lane of the last output must not expose an earlier result.
    begin = now();
    NSMutableArray *storage = [NSMutableArray array];
    NSMutableArray *values = [NSMutableArray array];
    const bool privateOutput = b.destinations || b.matrix;
    for (size_t i = 0; i < p.outputs.size(); ++i) {
        const auto &slot = p.outputs[i];
        size_t bytes = slot.elements() * ((slot.type & 255) / 8);
        id<MTLBuffer> buffer = privateOutput ? r.staging.buffers[i] : nil;
        if (buffer) ++r.sample.private_hits;
        else {
            auto t = now();
            buffer = [selectedDevice newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            r.sample.output_alloc_us += (now()-t)/1000.;
            ++r.sample.allocations;
            if (privateOutput && buffer) r.staging.keep(i,buffer);
        }
        void *dst = buffer.contents;
        if (!dst) return ENOMEM;
        auto t = now();
        bool finite = unpackFinite(slot,dst,r.loaded.address(slot));
        r.sample.unpack_us += (now()-t)/1000.;
        if (!finite) {
            ++r.profile.output_nonfinite;
            trial.refusal = "output-nonfinite";
            return 0;
        }
        [storage addObject:buffer];
        if (!b.destinations && !b.matrix) {
            MPSGraphTensorData *td = [objc_getClass("MPSGraphTensorData") alloc];
            td = [td initWithMTLBuffer:buffer shape:shapeArray(slot.shape) dataType:(MPSDataType)slot.type];
            if (!td) return ENOMEM;
            [values addObject:td];
        }
    }
    buffers = storage;
    verify |= trial.shift != nullptr;
    if (b.destinations && (!verify || r.samples < 4)) {
        for (size_t i = 0; i < p.outputs.size(); ++i) {
            id<MTLBuffer> out = storage[i];
            auto &slot = p.outputs[i];
            size_t bytes = slot.elements()*((slot.type & 255)/8);
            // Charge the same publication copy on a warm verification, but
            // never touch the application's reference result.
            if (verify && r.timingBytes.size() < bytes) r.timingBytes.resize(bytes);
            void *dst = verify ? r.timingBytes.data() : dense(b.destinations[i]).contents;
            memcpy(dst,out.contents,bytes);
        }
    }
    if (b.matrix) {
        id<MTLBuffer> out = storage[0];
        if (!verify) b.matrix->views[2].write(out.contents);
        else if (r.samples < 4) {
            // The customer's CB ran the reference. Charge the candidate for
            // writing its destination and retiring an empty CB too. Use a
            // private queue: a customer queue of depth one may already be full.
            if (!r.timingQueue) {
                r.timingQueue = [selectedDevice newCommandQueue];
                auto &v = b.matrix->views[2];
                auto &dst = r.timingOutput;
                dst.rows = v.rows; dst.columns = v.columns; dst.type = v.type;
                if (v.array) {
                    MPSNDArray *a = [objc_getClass("MPSNDArray") alloc];
                    dst.array = [a initWithDevice:selectedDevice descriptor:v.array.descriptor];
                } else dst.buffer = [selectedDevice newBufferWithLength:out.length options:MTLResourceStorageModeShared];
            }
            if (!r.timingOutput.array && !r.timingOutput.buffer) return ENOMEM;
            r.timingOutput.write(out.contents);
            guard.unlock();
            id<MTLCommandBuffer> empty = [r.timingQueue commandBuffer];
            [empty commit];
            [empty waitUntilCompleted];
            if (!empty || empty.status != MTLCommandBufferStatusCompleted) trial.refusal = "GPU-error";
        }
    } else if (b.executable) result = b.destinations ?: values;
    else if (!b.destinations) result = [NSDictionary dictionaryWithObjects:values forKeys:b.targets];
    trial.time.convert_back_us = (now()-begin)/1000.;
    return 0;
}
static Quality compare(const Plan &p, NSArray<MPSGraphTensorData *> *gpu, NSArray<id<MTLBuffer>> *dsp, const MatrixJob *matrix) {
    Quality quality;
    if ((!matrix && gpu.count != p.outputs.size()) || p.outputs.size() != dsp.count) {
        quality.exact = false;
        return quality;
    }
    for (size_t i = 0; i < p.outputs.size(); ++i) {
        auto &slot = p.outputs[i];
        auto td = gpu[i];
        if (!matrix && (td.dataType != slot.type || shapeOf(td.shape) != slot.shape)) { quality.exact = false; continue; }
        size_t n = slot.elements();
        std::vector<float> ref(n);
        if (matrix) matrix->views[2].read(ref.data());
        else [td.mpsndarray readBytes:ref.data() strideBytes:nullptr];
        void *got = dsp[i].contents;
        if (slot.type == i32) {
            if (memcmp(ref.data(),got,n*4)) quality.exact = false;
        } else if (slot.type == fp16) {
            std::vector<float> a(n), b(n);
            widen((uint16_t *)ref.data(),a.data(),n); widen((uint16_t *)got,b.data(),n);
            quality.compare(a.data(),b.data(),n);
        } else quality.compare(ref.data(),(float *)got,n);
    }
    return quality;
}
// NM_NPU_EXPORT=DIRECTORY saves each compiled graph once for a replay with
// `opd-npu bench DSP_DIRECTORY plans NAME`: the plan, its converted weights,
// the inputs of this call and Metal's answer. That is the program's data, so
// only whoever starts the program can ask for it. Nothing is overwritten.
// The .spans file comes last and only if all others were written.
static void exportGraph(const Bindings &b, const Plan &p, NSArray<MPSGraphTensorData *> *answers,
                        uint64_t graph, size_t specialization) {
    static NSString *directory = [] () -> NSString * {
        const char *path = getenv("NM_NPU_EXPORT");
        if (!path || !*path) return nil;
        return [NSFileManager.defaultManager stringWithFileSystemRepresentation:path length:strlen(path)];
    }();
    if (!directory || b.matrix) return;
    auto name = [NSString stringWithFormat:@"p%d-graph%llu-%zu",getpid(),graph,specialization];
    auto base = [directory stringByAppendingPathComponent:name];
    bool complete = true;
    auto save = [&](NSString *suffix, const void *bytes, size_t n) {
        auto data = [NSData dataWithBytesNoCopy:(void *)bytes length:n freeWhenDone:NO];
        NSError *error = nil;
        if (complete && ![data writeToFile:[base stringByAppendingString:suffix] options:NSDataWritingWithoutOverwriting error:&error]) {
            fprintf(stderr,"NM_NPU_EXPORT %s: %s\n",name.UTF8String,error.localizedDescription.UTF8String);
            complete = false;
        }
    };
    auto table = [NSMutableString string];
    save(@".plan",p.wire.data(),p.wire.size());
    for (size_t i = 0; i < p.spans.size(); ++i) {
        auto &span = p.spans[i];
        [table appendFormat:@"%u %u %u\n",span.use,span.offset,span.bytes];
        const bool out = span.use == OPD_NPU_SPAN_OUT;
        auto name = [NSString stringWithFormat:@".%zu.%s",i+1,out ? "ref" : "bin"];
        if (span.use == OPD_NPU_SPAN_CONST) save(name,p.weights.data(),p.weights.size());
        if (span.use != OPD_NPU_SPAN_IN && !out) continue;
        auto &slots = out ? p.outputs : p.inputs;
        for (size_t k = 0; k < slots.size(); ++k) {
            if (slots[k].offset != span.offset) continue;
            std::vector<float> values(slots[k].elements());
            std::vector<uint8_t> packed(slots[k].bytes());
            [(out ? answers : b.inputs)[k].mpsndarray readBytes:values.data() strideBytes:nullptr];
            pack(slots[k],values.data(),packed.data());
            save(name,packed.data(),packed.size());
        }
    }
    save(@".spans",table.UTF8String,[table lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
}
static double median(std::array<double,3> times) {
    std::sort(times.begin(),times.end());
    return times[1];
}
template<class Fallback>
static id runBound(id owner, const Bindings &b, Original original, uint64_t start, Fallback fallback) {
    auto cache = routes(owner);
    std::unique_lock guard(cache->mutex,std::try_to_lock);
    if (!guard) return fallback("graph-busy");
    Route *entry = nullptr;
    for (auto &it : cache->entries) if (it->signature == b.signature) { entry = it.get(); break; }
    if (!entry) {
        if (cache->entries.size() >= 8) return fallback("shape-limit");
        entry = cache->entries.emplace_back(std::make_unique<Route>()).get();
        entry->signature = b.signature;
        entry->decision.graph = cache->graph;
    }
    Route &r = *entry;
    r.sample = {};
    auto &d = r.decision;
    ++d.calls;
    d.compared = d.used = 0;
    r.beginCall();
    if (r.rejected) {
        report(d,d.reason,&r);
        guard.unlock();
        return original();
    }
    bool verify = r.due;
    double overhead = double(now()-start)/1000;
    double gpu = 0;
    id reference = nil;
    auto referenceRun = [&] {
        uint64_t before = now();
        reference = original();
        if (b.matrix) [b.command waitUntilCompleted];
        gpu = double(now()-before)/1000;
        if (b.matrix && b.command.status != MTLCommandBufferStatusCompleted) {
            report(d,"GPU-error",&r);
            return false;
        }
        return true;
    };
    if (verify) {
        if (!referenceRun()) return reference;
        if (r.plan.wire.empty()) {
            NSArray *outputs = b.results(reference);
            if (!b.matrix && !outputs) {
                report(d,"GPU-error",&r);
                return reference;
            }
            if (!b.build(r.plan,outputs)) {
                r.reject();
                report(d,r.plan.reason.empty() ? "unsupported" : r.plan.reason.c_str(),&r);
                return reference;
            }
            d.operators = r.plan.ops;
            exportGraph(b,r.plan,outputs,d.graph,cache->entries.size());
            r.profile.weight_bytes = uint32_t(r.plan.weights.size());
            r.profile.scratch_bytes = r.plan.scratch;
            r.profile.arena_bytes = r.plan.arena;
            r.profile.vtcm_bytes = r.plan.vtcm;
        }
    }
    id candidate = nil;
    NSArray *storage = nil;
    uint64_t before = now();
    Trial trial;
    int e = execute(r,b,verify,trial,candidate,storage);
    double npu = overhead+double(now()-before)/1000;
    if (e || trial.refusal) {
        if (e == EIO || e == ENOTSUP || e == ETIMEDOUT ||
            (verify && trial.refusal && !strcmp(trial.refusal,"output-nonfinite"))) r.reject();
        report(d,trial.refusal ?: failure(e),&r);
        guard.unlock();
        return verify ? reference : original();
    }
    if (trial.shift) {
        if (!verify && !referenceRun()) return reference;
        if (!strcmp(trial.shift,"input-growth")) ++r.profile.growth_checks;
        verify = true;
    }
    if (!verify) {
        d.used = 1;
        report(d,"verified-fast",&r);
        return candidate;
    }
    Quality quality = compare(r.plan,b.results(reference),storage,b.matrix);
    r.sample.gpu_us = gpu;
    r.sample.npu_us = npu;
    d.compared = 1;
    d.cosine = quality.cosine; d.l2 = quality.l2;
    if (!quality.acceptable()) {
        r.reject();
        const bool loose = quality.exact && d.cosine >= 0.998 && d.l2 <= 0.05;
        report(d,loose ? "reference-only" : "mismatch",&r);
        return reference;
    }
    r.due = false;
    for (size_t i = 0; i < r.plan.inputs.size(); ++i) r.ranges[i].observe(trial.peak[i]);
    if (r.samples < 4) {
        if (r.samples) {
            r.gpu[r.samples-1] = gpu;
            r.npu[r.samples-1] = npu;
            r.parts[r.samples-1] = trial.time;
        }
        ++r.samples;
        if (r.samples == 4) {
            r.finishTiming();
            d.gpu_us = median(r.gpu); d.npu_us = median(r.npu);
            for (auto part : {&NMNPUTimings::convert_us,&NMNPUTimings::submit_us,&NMNPUTimings::dsp_us,
                              &NMNPUTimings::wake_us,&NMNPUTimings::convert_back_us})
                r.profile.warm.*part = median({r.parts[0].*part,r.parts[1].*part,r.parts[2].*part});
            d.eligible = d.npu_us <= 0.90*d.gpu_us;
            if (!d.eligible) r.reject();
            report(d,d.eligible ? "qualified" : "slower",&r);
        } else {
            d.gpu_us = gpu; d.npu_us = npu;
            report(d,r.samples == 1 ? "verified" : "warm",&r);
        }
    } else report(d,trial.shift ?: "rechecked",&r);
    return reference;
}
static void commitMatrix(const MatrixJob &job, id<MTLCommandBuffer> cb, Original submit) {
    uint64_t start = now()-job.setup;
    Bindings b;
    b.command = cb;
    b.matrix = &job;
    b.signature = {job.views[0].rows,job.views[0].columns,job.views[1].columns,job.views[0].type};
    __block bool submitted = false;
    Original gpu = ^id{
        job.encode(cb);
        submit();
        submitted = true;
        return nil;
    };
    runBound(job.original,b,gpu,start,[&](const char *reason) {
        NMNPUDecision d{};
        d.graph = routes(job.original)->graph;
        report(d,reason);
        return gpu();
    });
    if (!submitted) submit();
}
// Compare raw instance variables, not properties: no getter of the program
// runs, and a private or future setting counts as a difference by itself.
static bool sameState(id a, id b, const char *except) {
    if (!a || !b || object_getClass(a) != object_getClass(b)) return false;
    for (Class cls = object_getClass(a); cls && cls != NSObject.class; cls = class_getSuperclass(cls)) {
        unsigned n = 0;
        std::unique_ptr<Ivar[],decltype(&free)> list(class_copyIvarList(cls,&n),free);
        for (unsigned i = 0; i < n; ++i) {
            const char *type = ivar_getTypeEncoding(list[i]);
            if (!strcmp(ivar_getName(list[i]),except)) continue;
            if (!type || !*type || *type == 'b') return false;
            if (*type == '@' || *type == '#') {
                // Compare values only within the class of the framework's own
                // default. Anything else could run the program's isEqual:.
                id x = object_getIvar(a,list[i]), y = object_getIvar(b,list[i]);
                if (x != y && (!x || !y || object_getClass(x) != object_getClass(y) || ![x isEqual:y])) return false;
                continue;
            }
            NSUInteger size = 0;
            NSGetSizeAndAlignment(type,&size,nullptr);
            auto at = [&](id o) { return (const char *)(__bridge void *)o + ivar_getOffset(list[i]); };
            if (!size || memcmp(at(a),at(b),size)) return false;
        }
    }
    return true;
}
static id member(id object, const char *name) {
    Ivar v = class_getInstanceVariable(object_getClass(object),name);
    return v ? object_getIvar(object,v) : nil;
}
// runAsync returns finished results, like run, when its descriptor waits and
// asks for nothing else: handlers, events, callables, devices and private
// controls all have to be as in a new descriptor. The public optimization
// level may differ. Its setter changes further members, so keep one template
// for each level instead of excepting members by name.
static MPSGraphExecutionDescriptor *plainWait;
static NSArray<MPSGraphCompilationDescriptor *> *plainCompilation;
static void prepareDescriptors() {
    auto execution = [] {
        MPSGraphExecutionDescriptor *d = [objc_getClass("MPSGraphExecutionDescriptor") new];
        d.waitUntilCompleted = YES;
        return d;
    };
    auto compilation = [] {
        NSMutableArray *levels = [NSMutableArray array];
        for (auto level : {MPSGraphOptimizationLevel0,MPSGraphOptimizationLevel1}) {
            MPSGraphCompilationDescriptor *d = [objc_getClass("MPSGraphCompilationDescriptor") new];
            d.optimizationLevel = level;
            [levels addObject:d];
        }
        return levels;
    };
    // Two new objects have to compare equal, or no descriptor ever will.
    auto x = execution(), y = execution();
    auto a = compilation(), b = compilation();
    if (!class_getInstanceVariable(object_getClass(x),"_compilationDescriptor") ||
        !sameState(x,y,"_compilationDescriptor") || !sameState(a[0],b[0],"") || !sameState(a[1],b[1],"")) return;
    plainCompilation = a;
    plainWait = x;
}
static bool onlyWaits(id descriptor) {
    if (!plainWait || !sameState(descriptor,plainWait,"_compilationDescriptor")) return false;
    id options = member(descriptor,"_compilationDescriptor");
    return !options || sameState(options,plainCompilation[0],"") || sameState(options,plainCompilation[1],"");
}
static bool synchronous(const Call &c) {
    const char *name = sel_getName(c.selector);
    if (!strncmp(name,"runWithMTLCommandQueue:",23)) return !c.descriptor;
    return c.kind == Kind::Graph && !strncmp(name,"runAsyncWithMTLCommandQueue:",28) && onlyWaits(c.descriptor);
}
// Once per graph: how the program calls it and where its tensors live.
// It explains a graph that stays on Metal before any plan exists.
static void describeCall(const Call &c, bool served) {
    static char seen;
    if (!stats || objc_getAssociatedObject(c.receiver,&seen)) return;
    objc_setAssociatedObject(c.receiver,&seen,@YES,OBJC_ASSOCIATION_RETAIN);
    if (!served) {
        fprintf(stderr,"NM_NPU_CALL graph=%llu api=%s descriptor=%s\n",routes(c.receiver)->graph,
                sel_getName(c.selector),c.descriptor ? "other" : "none");
        return;
    }
    auto tensors = [](id set) {
        std::string s;
        for (id item in set) {
            MPSGraphTensorData *td = [set isKindOfClass:NSDictionary.class] ? set[item] : item;
            if (object_getClass(td) != objc_getClass("MPSGraphTensorData")) { s += "[?]"; continue; }
            s += "[";
            for (NSNumber *n in td.shape) s += n.stringValue.UTF8String + std::string("x");
            id<MTLBuffer> b = objc_getAssociatedObject(td,&bufferKey);
            s += "type" + std::to_string(td.dataType) + (b ? ",storage" + std::to_string(b.storageMode) : ",untracked") + "]";
        }
        return s;
    };
    // The first operations that no builder hook understood. Whatever uses
    // their results is missing too and would only repeat the reason.
    std::string missing;
    if (c.kind == Kind::Graph) {
        NSMutableArray<MPSGraphTensor *> *todo = [(c.targets ?: [c.results allKeys]) mutableCopy];
        NSMutableSet *visited = [NSMutableSet set];
        while (todo.count) {
            auto t = todo.lastObject;
            [todo removeLastObject];
            if (captured(t) || [visited containsObject:t]) continue;
            [visited addObject:t];
            bool first = true;
            for (MPSGraphTensor *in in t.operation.inputTensors)
                if (!captured(in)) { first = false; [todo addObject:in]; }
            if (first) missing += std::string(missing.empty() ? "" : ",") + object_getClassName(t.operation);
        }
    }
    fprintf(stderr,"NM_NPU_CALL graph=%llu api=%s descriptor=%s idle=%d feeds=%s results=%s targets=%lu missing=%s\n",
            routes(c.receiver)->graph,sel_getName(c.selector),
            c.descriptor ? "waits" : "none",idle(),
            tensors(c.feeds).c_str(),tensors(c.results).c_str(),(unsigned long)[c.targets count],
            missing.empty() ? "none" : missing.c_str());
}
static id route(const Call &c, Original original) {
    if (depth) return original();
    Scope scope;
    auto fallback = [&](const char *reason) {
        NMNPUDecision d{};
        d.graph = routes(c.receiver)->graph;
        d.calls = ++deferred[unsigned(c.kind)];
        report(d,reason);
        return original();
    };
    if (c.kind == Kind::Matrix || c.kind == Kind::NDMatrix) {
        if (deferMatrix(c)) return nil;
        flush(c.queue);
        return fallback("matrix-layout-or-order");
    }
    const bool served = synchronous(c) && ![c.operations count];
    describeCall(c,served);
    if (!served)
        return fallback("async-encode-or-descriptor");
    if (object_getClass(c.receiver) != objc_getClass(c.kind == Kind::Graph ? "MPSGraph" : "MPSGraphExecutable") ||
        !([(MPSGraph *)c.receiver options] & MPSGraphOptionsSynchronizeResults)) return fallback("receiver-or-sync");
    id<MTLCommandQueue> q = c.queue;
    if (!q || object_getClass(q) != queueClass || q.device != selectedDevice) return fallback("device");
    auto start = now();
    if (!idle()) return fallback("outstanding-command-buffer");
    Bindings b;
    if (!b.prepare(c)) return fallback("untracked-or-layout");
    return runBound(c.receiver,b,original,start,fallback);
}
} // namespace nm_npu

extern "C" __attribute__((visibility("default"))) NMNPUDecision nm_npu_last_decision() {
    return nm_npu::last;
}

extern "C" __attribute__((visibility("default"))) NMNPUProfile nm_npu_last_profile() {
    return nm_npu::lastProfile;
}

extern "C" __attribute__((visibility("default"))) NMNPUSample nm_npu_last_sample() {
    return nm_npu::lastSample;
}

// The checker waits on the same session that will load and run its graphs.
// Application calls never sleep waiting for the module.
extern "C" __attribute__((visibility("default"))) int nm_npu_poll_ready() {
    if (!nm_npu::selectedDevice) return ENODEV;
    auto &s = nm_npu::Session::shared();
    std::unique_lock guard(s.mutex,std::try_to_lock);
    return guard ? s.connect() : EAGAIN;
}

void nm_npu_install(id<MTLDevice> device) {
    using namespace nm_npu;
    static const bool active = enabled();
    if (!active) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            if (!dlopen("/System/Library/Frameworks/MetalPerformanceShadersGraph.framework/MetalPerformanceShadersGraph",RTLD_NOW|RTLD_LOCAL)) return;
            selectedDevice = device;
            const char *s = getenv("NM_NPU_STATS");
            stats = s && !strcmp(s,"1");
#if OPD_NPU_SIMULATOR
            id<MTLCommandQueue> q = [device newCommandQueue];
            queueClass = object_getClass(q);
            Class cb = object_getClass(q.commandBuffer);
#else
            queueClass = objc_getClass("NMV2CommandQueue");
            Class cb = objc_getClass("NMV2CommandBuffer");
#endif
            if (!queueClass || !cb) return;
            observeSubmissions(cb);
            installMatrix(cb);
            installBuilders();
            prepareDescriptors();
            installEntries(route);
        }
    });
}
#if NM_V2_HOST_TEST
// Real NativeMetal queue and command buffer, host transport (no GPU).
// Exercise the actual deferred encoding boundary, not the Apple simulator's
// public commit hook. The tablet checker verifies the GEMM bytes.
extern "C" bool nm_npu_test_implicit(id<MTLDevice> device) {
    using namespace nm_npu;
    nm_npu_install(device);
    auto q = [device newCommandQueue];
    for (bool scheduled : {true,false}) {
        auto cb = q.commandBuffer;
        if (objc_getAssociatedObject(cb,&pendingKey) != NSNull.null || !idle()) return false;
        __block unsigned calls = 0;
        Pending work = ^(id<MTLCommandBuffer> buffer, Original submit) {
            if (submit && buffer.status == MTLCommandBufferStatusNotEnqueued) ++calls;
            if (submit) submit();
        };
        objc_setAssociatedObject(cb,&pendingKey,work,OBJC_ASSOCIATION_COPY);
        if (scheduled) [cb waitUntilScheduled];
        else [cb waitUntilCompleted];
        {
            std::lock_guard lock(submissionLock);
            if (![submitted containsObject:cb]) return false;
        }
        [cb waitUntilCompleted];
        if (calls != 1 || cb.status != MTLCommandBufferStatusCompleted || !idle()) return false;
    }
    return true;
}
#endif
#if OPD_NPU_SIMULATOR
extern "C" void nm_npu_test_disconnect() {
    auto &s = nm_npu::Session::shared();
    std::lock_guard guard(s.mutex);
    s.disconnect();
}
extern "C" uint64_t nm_npu_test_next_info() {
    auto &s = nm_npu::Session::shared();
    std::lock_guard guard(s.mutex);
    return s.client ? s.nextInfo : 0;
}
// Host-only plan export for replay in the companion DSP test harness.
extern "C" bool nm_npu_export_plan(MPSGraph *g, NSDictionary *feeds, NSArray *targets, NSString *base) {
    using namespace nm_npu;
    Bindings b;
    Plan plan;
    if (!b.prepare({Kind::Graph,g,nullptr,nil,feeds,targets,nil,nil,nil}) || !b.build(plan,nil)) return false;
    NSMutableString *spans = [NSMutableString string];
    for (auto &s : plan.spans) [spans appendFormat:@"%u %u %u\n",s.use,s.offset,s.bytes];
    printf("%s arena=%u scratch=%u weights=%zu vtcm=%u ops=%u\n",base.lastPathComponent.UTF8String,
           plan.arena,plan.scratch,plan.weights.size(),plan.vtcm,plan.ops);
    NSData *data = [NSData dataWithBytes:plan.wire.data() length:plan.wire.size()];
    NSData *table = [spans dataUsingEncoding:NSUTF8StringEncoding];
    return [data writeToFile:[base stringByAppendingPathExtension:@"plan"] options:NSDataWritingWithoutOverwriting error:nil] &&
           [table writeToFile:[base stringByAppendingPathExtension:@"spans"] options:NSDataWritingWithoutOverwriting error:nil];
}
extern "C" void nm_npu_test_install(id<MTLDevice> device) { nm_npu_install(device); }
#endif
