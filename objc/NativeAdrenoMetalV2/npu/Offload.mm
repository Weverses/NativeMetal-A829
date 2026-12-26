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
static bool stats;
static thread_local NMNPUDecision last;
static char routesKey;
static std::atomic<uint64_t> deferred[4]{};
struct Route {
    std::vector<Key> signature;
    Plan plan;
    Loaded loaded;
    NMNPUDecision decision{};
    std::array<double,3> gpu{}, npu{};
    unsigned samples = 0;
    bool rejected = false;
    id<MTLCommandQueue> timingQueue = nil;
    MatrixView timingOutput;
    void finishTiming() {
        timingQueue = nil;
        timingOutput = {};
    }
    void reject() {
        rejected = true;
        loaded.release();
        finishTiming();
        decision.eligible = 0;
        std::vector<uint8_t>().swap(plan.weights);
        std::vector<uint8_t>().swap(plan.wire);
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
    if (env) return true;
    NSDictionary *plist = [NSDictionary dictionaryWithContentsOfURL:[NSURL fileURLWithPath:@(prefs)] error:nil];
    id list = plist[@"EnabledProcesses"];
    return [list isKindOfClass:NSArray.class] && [list containsObject:@(name)];
}
static void report(NMNPUDecision &d, const char *reason, const Plan *p = nullptr) {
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
    fprintf(stderr,"NM_NPU graph=%llu call=%llu ops=%u opcodes=%s sizes=%s cosine=%.8f L2=%.8g gpu_us=%.2f npu_us=%.2f route=%s reason=%s sim=%u\n",
            d.graph,d.calls,d.operators,opcodes.c_str(),sizes.c_str(),d.cosine,d.l2,d.gpu_us,d.npu_us,
            d.used ? "NPU" : "GPU",d.reason,d.simulated);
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
        if (matrix) return matrix->build(p);
        Graph g;
        std::unordered_set<Key> seen;
        if (results.count != targets.count) return false;
        for (NSUInteger i = 0; i < targets.count; ++i) {
            auto n = captured(targets[i]);
            if (!describe(n,g,seen)) return false;
            auto td = results[i];
            if (![td isKindOfClass:objc_getClass("MPSGraphTensorData")] || td.dataType != n->op.out_dtype ||
                (td.dataType != fp32 && td.dataType != fp16 && td.dataType != i32)) return false;
            auto sh = shapeOf(td.shape);
            if (!count(sh)) return false;
            p.outputs.push_back({n->op.out_tensor,sh,td.dataType});
        }
        for (NSUInteger i = 0; i < feeds.count; ++i) {
            auto key = captured(feeds[i])->op.out_tensor;
            if (!seen.count(key)) return false;
            p.inputs.push_back({key,shapeOf(inputs[i].shape),inputs[i].dataType});
        }
        try { return compile(g,p); }
        catch (const std::length_error &) { p.reason = "plan-too-large"; return false; }
    }
};

static NSArray *shapeArray(const Shape &shape) {
    NSMutableArray *dims = [NSMutableArray array];
    for (auto d : shape) [dims addObject:@(d)];
    return dims;
}
static void transfer(const Slot &slot, void *metal, void *shared, bool input) {
    if (slot.type != fp32) {
        if (input) memcpy(shared,metal,slot.bytes());
        else memcpy(metal,shared,slot.bytes());
        return;
    }
    size_t channels = slot.is_nchw_conv ? slot.shape.back() : 1;
    size_t pixels = slot.elements()/channels;
    if (input) convert<true>((float *)metal,(uint16_t *)shared,pixels,channels);
    else convert<false>((float *)metal,(uint16_t *)shared,pixels,channels);
}
static int execute(Route &r, const Bindings &b, bool verify, id __strong &result, NSArray *__strong &buffers) {
    auto &p = r.plan;
    auto &s = Session::shared();
    std::unique_lock guard(s.mutex);
    int e = s.connect();
    if (!e) e = r.loaded.load(s,p);
    r.decision.simulated = s.simulated;
    if (e) { s.fail(e); return e; }
    for (NSUInteger i = 0; i < p.inputs.size(); ++i) {
        auto &slot = p.inputs[i];
        if (b.matrix) {
            std::vector<float> data(slot.elements());
            b.matrix->views[i].read(data.data());
            transfer(slot,data.data(),r.loaded.address(slot),true);
        } else transfer(slot,dense(b.inputs[i]).contents,r.loaded.address(slot),true);
    }
    opd_npu_run_stats run{};
    e = opd_npu_client_run(s.client,r.loaded.handle,2000,&run);
    if (e) { s.fail(e); return e; }

    // No client-visible write until the entire operation has succeeded. On
    // dual runs the candidate always occupies independent output storage.
    NSMutableArray *storage = [NSMutableArray array];
    NSMutableArray *values = [NSMutableArray array];
    for (NSUInteger i = 0; i < p.outputs.size(); ++i) {
        auto &slot = p.outputs[i];
        auto bytes = slot.elements() * ((slot.type & 255) / 8);
        id<MTLBuffer> buffer = b.destinations && !verify ? dense(b.destinations[i]) :
            [selectedDevice newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer || !buffer.contents) return ENOMEM;
        [storage addObject:buffer];
        if (!b.destinations && !b.matrix) {
            MPSGraphTensorData *td = [objc_getClass("MPSGraphTensorData") alloc];
            td = [td initWithMTLBuffer:buffer shape:shapeArray(slot.shape) dataType:(MPSDataType)slot.type];
            if (!td) return ENOMEM;
            [values addObject:td];
        }
    }
    for (NSUInteger i = 0; i < p.outputs.size(); ++i) {
        auto &slot = p.outputs[i];
        id<MTLBuffer> buffer = storage[i];
        transfer(slot,buffer.contents,r.loaded.address(slot),false);
    }
    buffers = storage;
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
            if (!empty || empty.status != MTLCommandBufferStatusCompleted) return EIO;
        }
    } else if (b.executable) result = b.destinations ?: values;
    else if (!b.destinations) result = [NSDictionary dictionaryWithObjects:values forKeys:b.targets];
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
    auto &d = r.decision;
    ++d.calls;
    d.compared = d.used = 0;
    if (r.rejected) {
        report(d,d.reason,&r.plan);
        guard.unlock();
        return original();
    }
    bool verify = r.samples < 4 || (d.calls-1)%1000 == 0;
    double overhead = double(now()-start)/1000;
    double gpu = 0;
    id reference = nil;
    if (verify) {
        uint64_t before = now();
        reference = original();
        if (b.matrix) [b.command waitUntilCompleted];
        gpu = double(now()-before)/1000;
        if (b.matrix && b.command.status != MTLCommandBufferStatusCompleted) {
            r.reject();
            report(d,"GPU-error",&r.plan);
            return reference;
        }
        if (r.plan.wire.empty()) {
            if (!b.build(r.plan,b.results(reference))) {
                r.reject();
                report(d,r.plan.reason.empty() ? "unsupported" : r.plan.reason.c_str(),&r.plan);
                return reference;
            }
            d.operators = r.plan.ops;
        }
    }
    id candidate = nil;
    NSArray *storage = nil;
    uint64_t before = now();
    int e = execute(r,b,verify,candidate,storage);
    double npu = overhead+double(now()-before)/1000;
    if (e) {
        if (e == EIO || e == ENOTSUP || e == ETIMEDOUT) r.reject();
        report(d,failure(e),&r.plan);
        guard.unlock();
        return verify ? reference : original();
    }
    if (!verify) {
        d.used = 1;
        report(d,"verified-fast",&r.plan);
        return candidate;
    }
    Quality quality = compare(r.plan,b.results(reference),storage,b.matrix);
    d.compared = 1;
    d.cosine = quality.cosine; d.l2 = quality.l2;
    if (!quality.acceptable()) {
        r.reject();
        const bool loose = quality.exact && d.cosine >= 0.998 && d.l2 <= 0.05;
        report(d,loose ? "reference-only" : "mismatch",&r.plan);
    } else if (r.samples < 4) {
        if (r.samples) { r.gpu[r.samples-1] = gpu; r.npu[r.samples-1] = npu; }
        ++r.samples;
        if (r.samples == 4) {
            r.finishTiming();
            d.gpu_us = median(r.gpu); d.npu_us = median(r.npu);
            d.eligible = d.npu_us <= 0.90*d.gpu_us;
            if (!d.eligible) r.reject();
            report(d,d.eligible ? "qualified" : "slower",&r.plan);
        } else {
            d.gpu_us = gpu; d.npu_us = npu;
            report(d,r.samples == 1 ? "verified" : "warm",&r.plan);
        }
    } else report(d,"rechecked",&r.plan);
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
    const char *name = sel_getName(c.selector);
    if (c.kind == Kind::Matrix || c.kind == Kind::NDMatrix) {
        if (deferMatrix(c)) return nil;
        flush(c.queue);
        return fallback("matrix-layout-or-order");
    }
    if (strncmp(name,"runWithMTLCommandQueue:",23) || c.descriptor || [c.operations count])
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
            installEntries(route);
        }
    });
}
#if OPD_NPU_SIMULATOR
extern "C" void nm_npu_test_install(id<MTLDevice> device) { nm_npu_install(device); }
#endif
