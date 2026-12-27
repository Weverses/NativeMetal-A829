// SPDX-License-Identifier: MIT
#import <uuid/uuid.h>
#import <Foundation/Foundation.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <errno.h>
#include <unistd.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <random>
#include <atomic>
#include <thread>
#include <string>
#include <vector>
#include "../Decision.h"
#include "../Convert.hpp"

using Tensor = MPSGraphTensor *;
using Data = MPSGraphTensorData *;
using Results = MPSGraphTensorDataDictionary *;
static id<MTLDevice> device;
static bool gpuOnly, noDaemon;
static NMNPUProfile (*profile)();
static NMNPUSample (*lastSample)();
static NMNPUDecision (*decision)();
static int (*pollReady)();
#if OPD_NPU_SIMULATOR
static void (*disconnectSession)();
static bool (*exportPlan)(MPSGraph *, NSDictionary *, NSArray *, NSString *);
static uint64_t (*nextInfo)();
#endif
static constexpr auto f32 = MPSDataTypeFloat32;
static constexpr auto nhwc = MPSGraphTensorNamedDataLayoutNHWC;
static constexpr auto hwio = MPSGraphTensorNamedDataLayoutHWIO;
static size_t count(NSArray *shape) {
    size_t n = 1;
    for (NSNumber *d in shape) n *= d.unsignedIntegerValue;
    return n;
}
static id<MTLBuffer> buffer(NSArray *shape, unsigned seed = 1) {
    size_t n = count(shape);
    auto b = [device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
    for (size_t i = 0; i < n; ++i) ((float *)b.contents)[i] = (int((i*7+seed)%23)-9)/16.0f;
    return b;
}
static Data data(NSArray *shape, unsigned seed = 1) {
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer(shape,seed) shape:shape dataType:f32];
}
static Tensor weights(MPSGraph *g, NSArray *shape) {
    std::vector<float> v(count(shape));
    for (size_t i = 0; i < v.size(); ++i) v[i] = (int((i*13+2)%17)-8)/64.0f;
    return [g constantWithData:[NSData dataWithBytes:v.data() length:v.size()*4] shape:shape dataType:f32];
}
static std::vector<float> read(Data td) {
    std::vector<float> result(count(td.shape));
    [td.mpsndarray readBytes:result.data() strideBytes:nullptr];
    return result;
}
#if OPD_NPU_SIMULATOR
static bool same(Data td, const std::vector<float> &expected) {
    if (!td || count(td.shape) != expected.size()) return false;
    auto output = read(td);
    if (td.dataType == MPSDataTypeInt32) return output == expected;
    nm_npu::Quality q;
    q.compare(expected.data(),output.data(),expected.size());
    return q.acceptable();
}

static std::vector<IMP> implementations() {
    std::vector<IMP> result;
    auto queue = [device newCommandQueue];
    for (Class cls in @[MPSGraph.class,MPSGraphTensorData.class,MPSGraphExecutable.class,MPSMatrixMultiplication.class,
                        MPSNDArrayMatrixMultiplication.class,object_getClass(queue.commandBuffer)]) {
        unsigned n;
        auto methods = class_copyMethodList(cls,&n);
        for (unsigned i = 0; i < n; ++i) result.push_back(method_getImplementation(methods[i]));
        free(methods);
    }
    return result;
}
#endif
static bool setup() {
    gpuOnly = getenv("NM_NPU_OFFLOAD") && !strcmp(getenv("NM_NPU_OFFLOAD"),"0");
    device = MTLCreateSystemDefaultDevice();
    if (!device) return false;
    void *library = nullptr;
#if OPD_NPU_SIMULATOR
    auto before = implementations();
    library = dlopen("build/npu/nm_npu_test.dylib",RTLD_NOW|RTLD_LOCAL);
    if (!library) { puts(dlerror()); return false; }
    auto install = (void(*)(id<MTLDevice>))dlsym(library,"nm_npu_test_install");
    if (!install) return false;
    install(device);
    exportPlan = (decltype(exportPlan))dlsym(library,"nm_npu_export_plan");
    disconnectSession = (decltype(disconnectSession))dlsym(library,"nm_npu_test_disconnect");
    nextInfo = (decltype(nextInfo))dlsym(library,"nm_npu_test_next_info");
    bool same = implementations() == before;
    bool off = !getenv("NM_NPU_OFFLOAD") || strcmp(getenv("NM_NPU_OFFLOAD"),"1");
    if (off != same) { puts("FAIL hook installation"); return false; }
    if (off) puts("PASS off: unchanged IMP inventory");
#else
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        auto path = _dyld_get_image_name(i);
        if (strstr(path,"/NMAdrenoMetal.bundle/Contents/MacOS/NMAdrenoMetal")) {
            library = dlopen(path,RTLD_NOLOAD|RTLD_LOCAL);
            break;
        }
    }
#endif
    decision = (decltype(decision))dlsym(library ?: RTLD_DEFAULT,"nm_npu_last_decision");
    profile = (decltype(profile))dlsym(library ?: RTLD_DEFAULT,"nm_npu_last_profile");
    lastSample = (decltype(lastSample))dlsym(library ?: RTLD_DEFAULT,"nm_npu_last_sample");
    pollReady = (decltype(pollReady))dlsym(library ?: RTLD_DEFAULT,"nm_npu_poll_ready");
    return decision && profile && pollReady && lastSample;
}

static bool waitForReady() {
    // INFO can itself block on IPC. Bound the entire wait, not just the
    // interval between two successful responses.
    auto done = dispatch_semaphore_create(0);
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    auto deadline = dispatch_time(DISPATCH_TIME_NOW,5*NSEC_PER_SEC);
    __block int error = EAGAIN;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
        while (clock_gettime_nsec_np(CLOCK_MONOTONIC)-start < 5*NSEC_PER_SEC) {
            error = pollReady();
            if (error != EAGAIN) break;
            usleep(100000);
        }
        dispatch_semaphore_signal(done);
    });
    bool timeout = dispatch_semaphore_wait(done,deadline) != 0;
    double ms = (clock_gettime_nsec_np(CLOCK_MONOTONIC)-start)/1e6;
    if (timeout || error) {
        printf("FAIL NPU startup wait_ms=%.1f reason=%s\n",ms,
               timeout || error == EAGAIN ? "READY timeout" : strerror(error));
        return false;
    }
    printf("READY wait_ms=%.1f\n",ms);
    return true;
}

static double median(std::vector<double> times) {
    std::sort(times.begin(),times.end());
    return (times[(times.size()-1)/2]+times[times.size()/2])/2;
}
static bool fallbackOK(const NMNPUDecision &d) {
    return !d.used && !d.compared && !strcmp(d.reason,"EPIPE") && !profile().submissions;
}

#include "Review.hpp"
#include "Oracle.hpp"
#include "Benchmark.hpp"

// A recycled DSP process can defer any sample, including the first one
// after qualification. Check the GPU result, but replace the lost timing.
struct Samples {
    int count = 0;
    RetryWindow retry;
    std::vector<double> wall;
    Oracle oracle;

    bool record(const char *label, const NMNPUDecision &d, double us) {
        if (!gpuOnly && !noDaemon && !strcmp(d.reason,"EAGAIN")) return retry.wait(label,count);
        retry.deadline = 0;
        if (count >= (gpuOnly || noDaemon ? 1 : 4) && !d.compared) wall.push_back(us);
        ++count;
        return true;
    }
};
static void printDecision(bool ok, const char *label, const NMNPUDecision &d, const NMNPUProfile &p,
                          const Samples &samples, bool used, const Benchmark *bench = nullptr) {
    double returned = samples.wall.empty() ? 0 : median(samples.wall);
    double gpuTime = d.gpu_us, npuTime = d.npu_us;
    printf("%s %s",ok?"PASS":"FAIL",label);
    if (bench) bench->print(gpuTime,npuTime);
    if (gpuOnly || noDaemon) {
        printf(" GPU-only=%.1fus%s%s npu_checked=%u worst_l2=%.8g\n",
               returned,noDaemon?" fallback=":"",noDaemon?d.reason:"",samples.oracle.checked,samples.oracle.worst.l2);
        return;
    }
    auto &t = p.warm;
    printf("%s GPU-only=%.1fus Metal + NPU=%.1fus convert=%.1fus submit=%.1fus DSP=%.1fus wake=%.1fus "
           "convert_back=%.1fus weights=%uB scratch=%uB arena=%uB vtcm=%uB returned=%.1fus used=%d "
           "cosine=%.7f L2=%.6g eagain=%u samples=%d npu_checked=%u worst_l2=%.8g min_cosine=%.8f exact=%u reason=%s\n",d.simulated?" [sim]":"",
           gpuTime,npuTime,t.convert_us,t.submit_us,t.dsp_us,t.wake_us,t.convert_back_us,
           p.weight_bytes,p.scratch_bytes,p.arena_bytes,p.vtcm_bytes,returned,used,d.cosine,d.l2,
           samples.retry.count,samples.count,samples.oracle.checked,samples.oracle.worst.l2,
           samples.oracle.worst.cosine,samples.oracle.worst.exact,d.reason);
}
static bool check(const char *label, MPSGraph *g, Results feeds, NSArray *targets, int runs = samplesPerCase,
                  bool supplied = false, bool executable = false, bool variant = false,
                  MPSGraphCompilationDescriptor *options = nil, Benchmark *bench = nullptr) {
    auto q = [device newCommandQueue];
    NSMutableDictionary *dest = [NSMutableDictionary dictionary];
    if (supplied) for (Tensor t in targets) dest[t] = data(t.shape);
    MPSGraphExecutable *exe = nil;
    if (executable) {
        auto types = [NSMutableDictionary dictionary];
        for (Tensor t in feeds) types[t] = [[MPSGraphShapedType alloc] initWithShape:feeds[t].shape dataType:t.dataType];
        exe = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device] feeds:types targetTensors:targets
                 targetOperations:nil compilationDescriptor:options];
        if (!exe) { printf("FAIL %s executable compilation\n",label); return false; }
    }
    NMNPUDecision last{};
    bool ok = true, checked = false, used = false;
    Samples samples;
    while (samples.count < runs) @autoreleasepool {
        double caller = bench ? bench->prepare(samples.count) : 0;
        Results live = bench ? bench->feeds : freshFeeds(feeds,samples.count);
        if (bench) bench->oracle(g,q);
        Results ref = bench ? bench->reference : gpuReference(g,q,live,targets);
        NSArray *inputs = exe ? [live objectsForKeys:exe.feedTensors notFoundMarker:(id)NSNull.null] : nil;
        uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        Results r;
        if (exe) {
            auto values = [exe runWithMTLCommandQueue:q inputsArray:inputs resultsArray:nil executionDescriptor:nil];
            r = [NSDictionary dictionaryWithObjects:values forKeys:exe.targetTensors];
        } else {
            // Both forms of a synchronous call take turns on the same route.
            auto wait = !bench && samples.count%2 ? waitOnly() : nil;
            if (supplied) {
                if (wait) [g runAsyncWithMTLCommandQueue:q feeds:live targetOperations:nil resultsDictionary:dest executionDescriptor:wait];
                else [g runWithMTLCommandQueue:q feeds:live targetOperations:nil resultsDictionary:dest];
                r = dest;
            } else if (wait) r = [g runAsyncWithMTLCommandQueue:q feeds:live targetTensors:targets targetOperations:nil executionDescriptor:wait];
            else r = [g runWithMTLCommandQueue:q feeds:live targetTensors:targets targetOperations:nil];
        }
        double us = (clock_gettime_nsec_np(CLOCK_MONOTONIC)-start)/1000.;
        last = decision();
        checked |= last.compared; used |= last.used;
        if (!samples.oracle.answers(ref,r,targets,last.used)) {
            printf("FAIL %s sample=%d reason=%s worst_l2=%.8g min_cosine=%.8f\n",label,samples.count+1,
                   last.reason,samples.oracle.worst.l2,samples.oracle.worst.cosine);
            ok = false;
        }
        if (bench) bench->finish(samples.count,caller,last,lastSample());
        if (!samples.record(label,last,us+caller)) return false;
    }
    const bool discrete = !strcmp(last.reason,"fp32-discrete");
    const bool consent = !strcmp(last.reason,"fp32-needs-consent") && !expectsFP32();
    if (gpuOnly || discrete || consent) ok &= !checked && !used && !profile().submissions;
    else if (noDaemon) ok &= fallbackOK(last) && !checked && !used;
    else if (variant && !checked) {
        // Some operations (notably convolutions) are explicitly batch-one.
        // The fallback still has to reproduce the GPU for every input.
        ok &= !used && (!strcmp(last.reason,"conv bad out_shape") || !strcmp(last.reason,"unsupported") ||
                        !strcmp(last.reason,"nearest-coordinates") || !strcmp(last.reason,"ENOTSUP") ||
                        !strcmp(last.reason,"plan-too-large"));
    } else if (!strcmp(last.reason,"mismatch") || !strcmp(last.reason,"reference-only")) {
        ok &= checked && !last.used && !last.eligible;
    } else ok &= checked && last.cosine >= 0.9995 && last.l2 <= 0.01 &&
            ((last.eligible && used && last.npu_us <= .90*last.gpu_us) ||
             (!strcmp(last.reason,"slower") && !used && last.npu_us > .90*last.gpu_us));
    printDecision(ok,label,last,profile(),samples,used,bench);
    return ok;
}
static Tensor conv(MPSGraph *g, Tensor x, int kernel, int out, int sx = 1, int sy = 1) {
    auto d = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:sx strideInY:sy dilationRateInX:1
               dilationRateInY:1 groups:1 paddingStyle:MPSGraphPaddingStyleTF_SAME dataLayout:nhwc weightsLayout:hwio];
    auto w = weights(g,@[@(kernel),@(kernel),x.shape.lastObject,@(out)]);
    return [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:d name:nil];
}
static Tensor depthwise(MPSGraph *g, Tensor x, int stride = 1) {
    auto d = [MPSGraphDepthwiseConvolution2DOpDescriptor descriptorWithStrideInX:stride strideInY:stride
              dilationRateInX:1 dilationRateInY:1 paddingLeft:0 paddingRight:0 paddingTop:0 paddingBottom:0
              paddingStyle:stride == 1 ? MPSGraphPaddingStyleTF_SAME : MPSGraphPaddingStyleTF_VALID
              dataLayout:nhwc weightsLayout:hwio];
    return [g depthwiseConvolution2DWithSourceTensor:x weightsTensor:weights(g,@[@3,@3,x.shape.lastObject,@1])
                                        descriptor:d name:nil];
}
static Tensor pool(MPSGraph *g, Tensor x, bool max, int size = 2) {
    auto desc = [MPSGraphPooling2DOpDescriptor descriptorWithKernelWidth:size kernelHeight:size strideInX:size
                 strideInY:size paddingStyle:MPSGraphPaddingStyleTF_VALID dataLayout:nhwc];
    return max ? [g maxPooling2DWithSourceTensor:x descriptor:desc name:nil]
               : [g avgPooling2DWithSourceTensor:x descriptor:desc name:nil];
}
static Tensor resize(MPSGraph *g, Tensor x, bool nearest, bool align = false) {
    return [g resizeTensor:x size:@[@12,@12] mode:nearest ? MPSGraphResizeNearest : MPSGraphResizeBilinear
               centerResult:YES alignCorners:align layout:nhwc name:nil];
}
static Tensor shuffle(MPSGraph *g, Tensor x, bool pixel) {
    return [g depthToSpace2DTensor:x widthAxis:2 heightAxis:1 depthAxis:3 blockSize:2 usePixelShuffleOrder:pixel name:nil];
}
#include "Networks.hpp"

static int networks(const char *name, NSString *directory = nil, int batch = 1) {
    bool matched = false;
    int failures = 0;
    for (const auto &w : workloads) @autoreleasepool {
        if (name && strcmp(w.name,name)) continue;
        matched = true;
        auto workload = w;
        std::string label(w.name);
        if (batch != 1) {
            workload.size -= batch == 2 ? 1 : 3;
            label += "-n"+std::to_string(batch)+"-"+std::to_string(workload.size);
        }
        // Each program qualifies independently and releases its arena
        // before the next one starts. Never share a timing verdict.
        for (bool reuse : {true,false}) @autoreleasepool {
            Network net;
            net.exportInputs = directory != nil;
            auto y = workload.make(net,batch);
#if OPD_NPU_SIMULATOR
            if (directory) {
                NSString *base = [directory stringByAppendingPathComponent:@(w.name)];
                if (!exportPlan || !exportPlan(net.g,net.feeds,@[y],base)) {
                    printf("FAIL export %s\n",w.name);
                    ++failures;
                }
                break;
            }
#endif
            Benchmark program(reuse,net.keys,y);
            failures += !check(label.c_str(),net.g,nil,@[y],samplesPerCase,reuse,false,batch != 1,nil,&program);
        }
    }
    if (!matched) {
        fprintf(stderr,"unknown workload: %s; choose",name);
        for (auto &w : workloads) fprintf(stderr," %s",w.name);
        fputc('\n',stderr);
        return 64;
    }
    return failures != 0;
}

static bool matrixCase(bool nd, bool half, int n = 16) {
    auto q = [device newCommandQueue];
    auto type = half ? MPSDataTypeFloat16 : f32;
    unsigned width = half ? 2 : 4;
    auto mm = [[MPSMatrixMultiplication alloc] initWithDevice:device resultRows:n resultColumns:n interiorColumns:n];
    auto kernel = [[MPSNDArrayMatrixMultiplication alloc] initWithDevice:device sourceCount:2];
    kernel.beta = 0;
    auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:n rowBytes:n*width dataType:type];
    auto spec = [MPSNDArrayDescriptor descriptorWithDataType:type shape:@[@(n),@(n)]];
    NSMutableArray *m = [NSMutableArray array], *buffers = [NSMutableArray array];
    size_t off = nd ? 0 : 64;
    size_t bytes = nd ? [[[MPSNDArray alloc] initWithDevice:device descriptor:spec] resourceSize] : n*n*width;
    std::vector<uint8_t> dense[4];
    for (int i = 0; i < 4; ++i) {
        auto b = [device newBufferWithLength:off+bytes options:MTLResourceStorageModeShared];
        memset(b.contents,0,b.length);
        if (nd) dense[i].resize(n*n*width);
        [buffers addObject:b];
        if (nd) [m addObject:[[MPSNDArray alloc] initWithBuffer:b offset:off descriptor:spec]];
        else [m addObject:[[MPSMatrix alloc] initWithBuffer:b offset:off descriptor:desc]];
    }
    auto raw = [&](int i) { return (uint8_t *)[(id<MTLBuffer>)buffers[i] contents]+off; };
    auto values = [&](int i) { return nd ? dense[i].data() : raw(i); };
    auto encode = [&](id<MTLCommandBuffer> cb, int index) {
        if (nd) [kernel encodeToCommandBuffer:cb sourceArrays:@[m[0],m[1]] destinationArray:m[index]];
        else [mm encodeToCommandBuffer:cb leftMatrix:m[0] rightMatrix:m[1] resultMatrix:m[index]];
    };
    auto label = std::string(nd?"nd-matrix-f":"matrix-f")+std::to_string(width*8);
    if (n != 16) label += "-"+std::to_string(n);
    bool ok = true, compared = false;
    NMNPUDecision d{};
    NMNPUProfile parts{};
    Samples samples;
    for (int i = 0; i < samplesPerCase+2;) @autoreleasepool {
        bool dirty = i == samplesPerCase, handler = i == samplesPerCase+1;
        for (int input = 0; input < 2; ++input) randomInput(values(input),n*n,type,i,input);
        if (dirty) memset(values(0),0,width*n*n);
        if (nd) for (int j : {0,1}) [(MPSNDArray *)m[j] writeBytes:values(j) strideBytes:nullptr];
        auto gpu = q.commandBuffer;
        // A handler before encode forces immediate GPU encoding.
        [gpu addCompletedHandler:^(id<MTLCommandBuffer>) {}];
        encode(gpu,3);
        [gpu commit]; [gpu waitUntilCompleted];
        if (gpu.status != MTLCommandBufferStatusCompleted || decision().used) return false;
        uint8_t first[4];
        memcpy(first,raw(0),width);
        memset(raw(0),0xff,width);
        memset(raw(2),0xff,bytes);
        auto start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        auto cb = q.commandBuffer;
        if (dirty) {
            auto blit = [cb blitCommandEncoder];
            [blit fillBuffer:buffers[0] range:NSMakeRange(off,bytes) value:0];
            [blit endEncoding];
        }
        encode(cb,2);
        // A write after encoding but before submission must be visible.
        memcpy(raw(0),first,width);
        __block unsigned completions = 0;
        if (handler) [cb addCompletedHandler:^(id<MTLCommandBuffer>) { ++completions; }];
        [cb commit]; [cb waitUntilCompleted];
        double us = (clock_gettime_nsec_np(CLOCK_MONOTONIC)-start)/1000.;
        ok &= cb.status == MTLCommandBufferStatusCompleted && (!handler || completions == 1);
        bool served = !dirty && !handler && decision().used;
        if (nd) for (int j : {2,3}) [(MPSNDArray *)m[j] readBytes:values(j) strideBytes:nullptr];
        ok &= samples.oracle.compare(values(3),values(2),type,n*n,served);
        if (noDaemon) ok &= !memcmp(values(3),values(2),n*n*width);
        samples.oracle.checked += served;
        if (dirty || handler) { ++i; continue; }
        d = decision(); parts = profile(); compared |= d.compared;
        if (!samples.record(label.c_str(),d,us)) return false;
        if (noDaemon && strcmp(d.reason,"fp32-needs-consent")) ok &= fallbackOK(d);
        i = samples.count;
    }
    if (gpuOnly || noDaemon) ok &= !compared && !samples.oracle.checked;
    else if (!half && !strcmp(d.reason,"fp32-needs-consent"))
        ok &= !compared && !samples.oracle.checked && !expectsFP32();
    else ok &= compared && (samples.oracle.checked || !strcmp(d.reason,"slower") ||
                             !strcmp(d.reason,"mismatch") || !strcmp(d.reason,"reference-only"));
    printDecision(ok,label.c_str(),d,parts,samples,samples.oracle.checked != 0);
    return ok;
}
static int matrices(int n = 16) {
    int failed = 0;
    for (bool nd : {false,true}) for (bool half : {false,true}) failed += !matrixCase(nd,half,n);
    return failed != 0;
}

static int cases(int batch = 1) {
    int failures = 0;
    bool variant = batch > 1;
    int side = batch == 1 ? 6 : batch == 2 ? 7 : 9;
    auto normal = @[@(batch),@(side),@(side),@4];
    std::string suffix = variant ? "-n"+std::to_string(batch)+"-"+std::to_string(side) : "";
    auto test = [&](const char *name, auto make, NSArray *shape = nil) {
        @autoreleasepool {
            auto g = [MPSGraph new];
            auto dims = shape ?: normal;
            auto x = [g placeholderWithShape:dims dataType:f32 name:nil];
            auto y = make(g,x);
            if (!check((name+suffix).c_str(),g,@{x:data(dims)},@[y],samplesPerCase,false,false,variant)) ++failures;
        }
    };
#define CASE(name, expr) test(name, [](MPSGraph *g, Tensor x) { return (expr); })
    CASE("relu",[g reLUWithTensor:x name:nil]);
    CASE("relu6",[g clampWithTensor:x minValueTensor:[g constantWithScalar:0 dataType:f32]
                                  maxValueTensor:[g constantWithScalar:6 dataType:f32] name:nil]);
    CASE("tanh",[g tanhWithTensor:x name:nil]);
    CASE("sigmoid",[g sigmoidWithTensor:x name:nil]);
    CASE("neg",[g negativeWithTensor:x name:nil]);
    CASE("abs",[g absoluteWithTensor:x name:nil]);
    CASE("sqrt",[g squareRootWithTensor:[g absoluteWithTensor:x name:nil] name:nil]);
    CASE("rsqrt",[g reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:1 dataType:f32] name:nil] name:nil]);
    CASE("exp",[g exponentWithTensor:x name:nil]);
    CASE("add",[g additionWithPrimaryTensor:x secondaryTensor:x name:nil]);
    CASE("sub",[g subtractionWithPrimaryTensor:[g constantWithScalar:1 dataType:f32] secondaryTensor:x name:nil]);
    CASE("mul",[g multiplicationWithPrimaryTensor:x secondaryTensor:weights(g, @[@4]) name:nil]);
    CASE("div",[g divisionWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:2 dataType:f32] name:nil]);
    CASE("min",[g minimumWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:.25 dataType:f32] name:nil]);
    CASE("max",[g maximumWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:.25 dataType:f32] name:nil]);
    test("last-dimension-broadcast",[](MPSGraph *g, Tensor x) {
        return [g additionWithPrimaryTensor:x secondaryTensor:weights(g,@[@4]) name:nil];
    },@[@(batch),@3,@5,@4]);
    test("general-broadcast",[](MPSGraph *g, Tensor x) {
        return [g additionWithPrimaryTensor:x secondaryTensor:weights(g,@[@1,@3,@1,@4]) name:nil];
    },@[@(batch),@3,@5,@4]);
    CASE("softmax",[g softMaxWithTensor:x axis:-1 name:nil]);
    CASE("sum",[g reductionSumWithTensor:x axis:1 name:nil]);
    CASE("reduce-max",[g reductionMaximumWithTensor:x axis:2 name:nil]);
    CASE("mean",[g meanOfTensor:x axes:@[@1] name:nil]);
    CASE("argmax",[g reductionArgMaximumWithTensor:x axis:3 name:nil]);
    CASE("conv-bias-relu",[g reLUWithTensor:[g additionWithPrimaryTensor:conv(g,x,3,4)
                           secondaryTensor:weights(g,@[@4]) name:nil] name:nil]);
    CASE("conv-ig3",conv(g,x,3,8));
    CASE("conv-1x1",conv(g,x,1,5));
    CASE("conv-unequal-strides",conv(g,x,3,5,2,1));
    CASE("dwconv",depthwise(g,x));
    CASE("pool-avg",pool(g,x,false));
    CASE("pool-max",pool(g,x,true));
    CASE("pool-global",pool(g,x,false,x.shape[1].intValue));
    CASE("nearest",resize(g,x,true));
    CASE("bilinear",resize(g,x,false));
    CASE("align-corners",resize(g,x,false,true));
    CASE("slice",[g sliceTensor:x dimension:1 start:1 length:3 name:nil]);
    CASE("transpose",[g transposeTensor:x dimension:1 withDimension:3 name:nil]);
    CASE("concat-pair",([g concatTensors:@[x,x] dimension:1 name:nil]));
    CASE("pixel-shuffle",shuffle(g,x,true));
    CASE("depth-to-space",shuffle(g,x,false));
    CASE("tile",([g tileTensor:x withMultiplier:@[@1,@1,@2,@1] name:nil]));
    CASE("concat",([g concatTensors:@[x,x,x,x,x] dimension:3 name:nil]));
    CASE("reshape",([g reshapeTensor:x withShape:@[@(-1),@4] name:nil]));
    CASE("norm",([g normalizationWithTensor:x meanTensor:weights(g,@[@4]) varianceTensor:[g constantWithScalar:1 shape:@[@4] dataType:f32]
           gammaTensor:weights(g,@[@4]) betaTensor:weights(g,@[@4]) epsilon:1e-5 name:nil]));
    CASE("folded-pad",depthwise(g,[g padTensor:x withPaddingMode:MPSGraphPaddingModeZero
                 leftPadding:@[@0,@0,@0,@0] rightPadding:@[@0,@1,@1,@0] constantValue:0 name:nil],2));
    for (auto mode : {MPSGraphPaddingModeConstant,MPSGraphPaddingModeReflect,MPSGraphPaddingModeClampToEdge}) {
        test(mode == 0 ? "pad" : mode == 1 ? "reflect" : "edge",[=](MPSGraph *g,Tensor x) {
            return [g padTensor:x withPaddingMode:mode leftPadding:@[@0,@1,@2,@0]
                     rightPadding:@[@0,@2,@1,@0] constantValue:0 name:nil];
        });
    }
    for (auto mode : {"lt","gt","ge","eq"}) {
        test(mode,[=](MPSGraph *g, Tensor x) {
            auto v = [g constantWithScalar:0 dataType:f32];
            Tensor pred = !strcmp(mode,"lt") ? [g lessThanWithPrimaryTensor:x secondaryTensor:v name:nil] :
                !strcmp(mode,"gt") ? [g greaterThanWithPrimaryTensor:x secondaryTensor:v name:nil] :
                !strcmp(mode,"ge") ? [g greaterThanOrEqualToWithPrimaryTensor:x secondaryTensor:v name:nil] :
                                     [g equalWithPrimaryTensor:x secondaryTensor:v name:nil];
            return [g selectWithPredicateTensor:pred truePredicateTensor:v falsePredicateTensor:x name:nil];
        });
    }
    test("gather",[](MPSGraph *g, Tensor x) {
        int32_t indices[] = {3,0,2};
        auto idx = [g constantWithData:[NSData dataWithBytes:indices length:sizeof(indices)] shape:@[@3] dataType:MPSDataTypeInt32];
        return [g gatherWithUpdatesTensor:x indicesTensor:idx axis:1 batchDimensions:0 name:nil];
    },@[@(variant ? 5 : 4),@8]);
    test("gemm",[](MPSGraph *g, Tensor x) {
        return [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:weights(g,@[@8,@5]) name:nil];
    },@[@(variant ? 5 : 4),@8]);
    test("batch-matmul",[](MPSGraph *g, Tensor x) {
        return [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:weights(g,@[x.shape[0],@8,@5]) name:nil];
    },@[@(batch),@(variant ? 5 : 4),@8]);
    CASE("super-resolution",shuffle(g,[g reLUWithTensor:conv(g,x,3,12) name:nil],true));
    CASE("face-tracking",conv(g,depthwise(g,[g reLUWithTensor:conv(g,x,1,8) name:nil]),1,4));
    CASE("segmentation",[g softMaxWithTensor:resize(g,conv(g,x,3,3),false) axis:-1 name:nil]);
    CASE("classification",[g softMaxWithTensor:pool(g,conv(g,x,1,8),false,x.shape[1].intValue) axis:3 name:nil]);
#undef CASE
    @autoreleasepool {
        auto g = [MPSGraph new];
        auto x = [g placeholderWithShape:normal dataType:f32 name:nil];
        auto y = [g reLUWithTensor:x name:nil];
        auto feeds = @{x:data(normal)};
        auto z = [g reductionArgMaximumWithTensor:x axis:3 name:nil];
        failures += !check(("multi-output"+suffix).c_str(),g,feeds,@[y,z]);
        failures += !check(("supplied"+suffix).c_str(),g,feeds,@[y],samplesPerCase,true);
        failures += !check(("executable"+suffix).c_str(),g,feeds,@[y],samplesPerCase,false,true);
    }
    return (failures + matrices(variant ? 11+2*batch : 16)) != 0;
}

#if OPD_NPU_SIMULATOR
static size_t footprint() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&info,&n) != KERN_SUCCESS) return 0;
    return info.phys_footprint;
}
static int stress() {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto dims = @[@4,@16];
    auto x = [g placeholderWithShape:dims dataType:f32 name:nil];
    auto y = [g reLUWithTensor:x name:nil];
    auto b = buffer(dims);
    auto input = [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:dims dataType:f32];
    auto feeds = @{x:input};
    size_t start = 0;
    int rechecks = 0, routed = 0;
    bool ok = true;
    for (int i = 0; i < 10100; ++i) @autoreleasepool {
        if (i == 100) start = footprint();
        float value = 1 + (i%16)/32.f;
        ((float *)b.contents)[0] = value;
        auto out = [g runWithMTLCommandQueue:q feeds:feeds targetTensors:@[y] targetOperations:nil][y];
        auto d = decision();
        if (d.used) {
            auto ref = gpuReference(g,q,feeds,@[y])[y];
            ok &= same(out,read(ref));
            ++routed;
        }
        if (!strcmp(d.reason,"rechecked")) {
            bool early = i == 4 || (i >= 7 && i <= 511 && std::has_single_bit(unsigned(i+1)));
            ok &= (early || i % 1000 == 0) && d.compared;
            ++rechecks;
        }
        if (read(out)[0] != value) ok = false;
    }
    size_t end = footprint();
    ok &= start && end && end <= start+8*1024*1024 && rechecks == 18 && routed;
    printf("%s 10000 runs after 100 warmup, footprint delta=%lld B, npu_checked=%d rechecks=%d\n",
           ok?"PASS":"FAIL",(long long)end-(long long)start,routed,rechecks);
    return !ok;
}
static int varied() {
    int failures = 0;
    std::mt19937 rng(123);
    for (int i = 0; i < 16; ++i) @autoreleasepool {
        auto g = [MPSGraph new];
        auto dims = @[@(1+rng()%13),@(1+rng()%43)];
        auto x = [g placeholderWithShape:dims dataType:f32 name:nil];
        auto y = x;
        unsigned steps = 2+rng()%8;
        for (unsigned j = 0; j < steps; ++j) {
            switch (rng()%5) {
                case 0: y = [g absoluteWithTensor:y name:nil]; break;
                case 1: y = [g sigmoidWithTensor:y name:nil]; break;
                case 2: y = [g negativeWithTensor:y name:nil]; break;
                case 3: y = [g additionWithPrimaryTensor:y secondaryTensor:x name:nil]; break;
                default: y = [g multiplicationWithPrimaryTensor:y secondaryTensor:[g constantWithScalar:0.5 dataType:f32] name:nil]; break;
            }
        }
        auto name = "random-"+std::to_string(i);
        failures += !check(name.c_str(),g,@{x:data(dims,i)},@[y]);
    }
    @autoreleasepool {
        auto g = [MPSGraph new];
        auto sh = @[@4,@8];
        auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
        auto y = [g negativeWithTensor:x name:nil];
        auto z = [g absoluteWithTensor:y name:nil];
        auto view = [g reshapeTensor:y withShape:@[@8,@4] name:nil];
        auto feeds = @{x:data(sh)};
        auto verify = [&](const char *name, NSArray *targets, unsigned ops) {
            failures += !check(name,g,feeds,targets);
            auto d = decision();
            if (d.operators != ops) {
                printf("FAIL %s expected %u ops, got %u\n",name,ops,d.operators);
                ++failures;
            }
        };
        verify("direct-out",@[y],1);             // No intermediate allocation or copy.
        verify("output-also-read",@[y,z],3);    // Preserve y for z, then copy it.
        verify("output-reshape",@[view],2);      // Same bytes but different dimensions.
        verify("aliased-targets",@[y,view],3);   // Two destinations share one producer.
    }
    @autoreleasepool {
        auto g = [MPSGraph new];
        auto sh = @[@1536,@2048];
        auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
        // A terminal ReLU now binds directly to OUT. Keep a live 6 MiB intermediate.
        auto y = [g negativeWithTensor:[g reLUWithTensor:x name:nil] name:nil];
        failures += !check("external-scratch",g,@{x:data(sh)},@[y]);
        if (profile().scratch_bytes != count(sh)*2) ++failures;
    }
    auto g = [MPSGraph new];
    auto x = [g placeholderWithShape:@[@(-1),@8] dataType:f32 name:nil];
    auto y = [g reLUWithTensor:x name:nil];
    auto q = [device newCommandQueue];
    bool ok = true;
    for (int rows = 1; rows <= 20; ++rows) @autoreleasepool {
        auto sh = @[@(rows),@8];
        auto input = data(sh);
        auto ref = read(input);
        for (float &v : ref) v = std::max(0.f,v);
        auto out = [g runWithMTLCommandQueue:q feeds:@{x:input} targetTensors:@[y] targetOperations:nil][y];
        auto d = decision();
        ok &= same(out,ref) && (rows <= 8 ? d.compared && d.calls == 1 : !strcmp(d.reason,"shape-limit"));
    }
    printf("%s dynamic graph, 20 shapes, eight cached\n",ok?"PASS":"FAIL");
    return !ok || failures;
}
static int threads() {
    std::atomic<int> errors{0}, comparisons{0};
    std::vector<std::thread> workers;
    for (unsigned i = 0; i < 4; ++i) workers.emplace_back([&,i] {
        @autoreleasepool {
            auto g = [MPSGraph new];
            auto sh = @[@(i+2),@32];
            auto q = [device newCommandQueue];
            auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
            auto y = [g negativeWithTensor:x name:nil];
            for (int j = 0; j < 200; ++j) @autoreleasepool {
                auto input = data(sh,i+j);
                auto ref = read(input);
                for (float &v : ref) v = -v;
                auto out = [g runWithMTLCommandQueue:q feeds:@{x:input} targetTensors:@[y] targetOperations:nil][y];
                auto d = decision();
                if (d.compared) ++comparisons;
                if (d.used) ref = read(gpuReference(g,q,@{x:input},@[y])[y]);
                if (!same(out,ref)) ++errors;
            }
        }
    });
    for (auto &t : workers) t.join();
    bool ok = !errors && comparisons;
    printf("%s four threads, 800 calls, %d comparisons, %d errors\n",ok?"PASS":"FAIL",int(comparisons),int(errors));
    return !ok;
}
static int fault(const char *expect) {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto sh = @[@8,@16];
    auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
    auto y = [g negativeWithTensor:x name:nil];
    auto z = [g reLUWithTensor:x name:nil];
    bool ok = true;
    for (int i = 0; i < 3; ++i) @autoreleasepool {
        if (i && !strcmp(expect,"EAGAIN")) usleep(110000);
        auto td = data(sh,i+3);
        auto ref = read(td), other = ref;
        for (float &v : ref) v = -v;
        for (float &v : other) v = std::max(0.f,v);
        auto dest = @{y:data(sh),z:data(sh)};
        [g runWithMTLCommandQueue:q feeds:@{x:td} targetOperations:nil resultsDictionary:dest];
        auto d = decision();
        ok &= !d.used && same(dest[y],ref) && same(dest[z],other);
        ok &= !strcmp(d.reason,expect) && d.calls == uint64_t(i+1);
        if (!strcmp(expect,"EAGAIN")) ok &= profile().submissions == uint64_t(i+1);
        if (!strcmp(expect,"EIO")) ok &= profile().submissions == 1;
        if (!strcmp(expect,"output-nonfinite"))
            ok &= profile().submissions == 1 && profile().output_nonfinite == 1;
    }
    printf("%s %s: GPU outputs preserved on three calls\n",ok?"PASS":"FAIL",expect);
    return !ok;
}

// Bypass the checker's preflight. Ordinary applications must get correct
// GPU results throughout startup and verify the very same graph afterward.
static int startup() {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto sh = @[@4,@16];
    auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
    auto y = [g negativeWithTensor:x name:nil];
    auto input = data(sh);
    auto ref = read(input);
    for (float &v : ref) v = -v;
    auto feeds = @{x:input};
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC), last = 0;
    unsigned polls = 0, fallbacks = 0;
    bool ok = true, verified = false;
    while (clock_gettime_nsec_np(CLOCK_MONOTONIC)-start < 5*NSEC_PER_SEC) @autoreleasepool {
        auto out = [g runWithMTLCommandQueue:q feeds:feeds targetTensors:@[y] targetOperations:nil][y];
        auto d = decision();
        uint64_t next = nextInfo();
        ok &= same(out,ref) && !d.used && next && d.calls == fallbacks+1;
        if (next != last) {
            ok &= next >= last + 100*NSEC_PER_MSEC;
            last = next;
            ++polls;
        }
        if (d.compared) {
            verified = !strcmp(d.reason,"verified") && profile().submissions == 1;
            break;
        }
        ok &= !strcmp(d.reason,"EAGAIN") && !profile().submissions;
        ++fallbacks;
        usleep(10000);
    }
    double ms = (clock_gettime_nsec_np(CLOCK_MONOTONIC)-start)/1e6;
    ok &= verified && ms >= 1000 && polls >= 2 && fallbacks > polls;
    printf("%s retained session: %u GPU fallbacks, %u INFO queries, first comparison at %.1f ms\n",
           ok?"PASS":"FAIL",fallbacks,polls,ms);
    return !ok;
}
static bool rangeCase(MPSDataType type) {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    // 33 pixels exercise a final partial band; 99 elements include a
    // scalar tail on the direct FP16 path.
    auto sh = @[@1,@3,@11,@3];
    auto a = [g placeholderWithShape:sh dataType:type name:nil];
    auto b = [g placeholderWithShape:sh dataType:type name:nil];
    auto x = [g negativeWithTensor:a name:nil];
    auto y = [g multiplicationWithPrimaryTensor:b secondaryTensor:[g constantWithScalar:40000 dataType:type] name:nil];
    auto alloc = [&] { return [device newBufferWithLength:count(sh)*4 options:MTLResourceStorageModeShared]; };
    auto wrap = [&](id<MTLBuffer> buf) { return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:sh dataType:type]; };
    auto left = alloc(), right = alloc(), outX = alloc(), outY = alloc();
    auto feeds = @{a:wrap(left),b:wrap(right)}, outputs = @{x:wrap(outX),y:wrap(outY)};
    auto set = [=](id<MTLBuffer> buf, size_t i, float v) {
        if (type == f32) ((float *)buf.contents)[i] = v;
        else ((__fp16 *)buf.contents)[i] = v;
    };
    auto get = [=](id<MTLBuffer> buf, size_t i) {
        return type == f32 ? ((float *)buf.contents)[i] : float(((__fp16 *)buf.contents)[i]);
    };
    for (size_t i = 0; i < count(sh); ++i) { set(left,i,8); set(right,i,.5f); }
    auto run = [&] {
        [g runWithMTLCommandQueue:q feeds:feeds targetOperations:nil resultsDictionary:outputs];
        return decision();
    };
    bool ok = true;
    Oracle oracle;
    auto expect = [&](const char *reason, uint64_t n) {
        auto ref = gpuReference(g,q,feeds,@[x,y]);
        auto d = run();
        if (d.used) ok &= oracle.answers(ref,outputs,@[x,y],true);
        if (strcmp(d.reason,reason) || profile().submissions != n) {
            fprintf(stderr,"expected %s / %llu, saw %s / %llu\n",reason,n,d.reason,profile().submissions);
            ok = false;
        }
        return d;
    };
    set(left,98,NAN);
    // Do not assume a particular GPU NaN canonicalization or half rounding.
    auto reference = [&] {
        auto rx = alloc(), ry = alloc();
        [g runAsyncWithMTLCommandQueue:q feeds:feeds targetOperations:nil
             resultsDictionary:@{x:wrap(rx),y:wrap(ry)} executionDescriptor:metalOnly()];
        requireMetal();
        return std::pair{rx,ry};
    };
    auto cold = reference();
    ok &= !expect("input-nonfinite",0).used &&
          !memcmp(cold.first.contents,outX.contents,count(sh)*((type & 255)/8));
    set(left,98,8);
    for (int i = 0; i < 4; ++i) ok &= run().compared;
    ok &= expect("verified-fast",5).used;
    set(right,4,-1); // exactly twice is still trusted
    ok &= expect("verified-fast",6).used;
    set(right,4,-1.25f); // independent of the larger left-input peak
    auto larger = reference();
    auto growth = expect("input-growth",7);
    ok &= growth.compared && !growth.used && get(outY,4) == get(larger.second,4) && profile().growth_checks == 1;
    ok &= expect("verified-fast",8).used;
    set(left,3,-INFINITY);
    ok &= !expect("input-nonfinite",8).used && get(outX,3) == INFINITY;
    set(left,3,8);
    if (type == f32) {
        set(left,98,-70000);
        ok &= !expect("input-range",8).used && get(outX,98) == 70000 && profile().input_range == 1;
        set(left,98,8);
    }
    set(right,98,2); // finite inputs; only the last output overflows in half
    auto bad = expect("output-nonfinite",9);
    ok &= !bad.used && get(outX,98) == -8 && get(outY,98) == (type == f32 ? 80000 : INFINITY);
    set(right,98,.5f);
    ok &= expect("verified-fast",10).used && get(outY,98) == 20000;
    auto p = profile();
    ok &= p.output_nonfinite == 1 && p.input_nonfinite == 2 && p.growth_checks == 1;
    printf("%s per-call f%u peaks, growth recheck, nonfinite input/output, recovery npu_checked=%u worst_l2=%.8g\n",
           ok?"PASS":"FAIL",type & 255,oracle.checked,oracle.worst.l2);
    return ok;
}

static int ranges() {
    int failed = !rangeCase(f32);
    failed += !rangeCase(MPSDataTypeFloat16);
    // A finite but inaccurate half candidate still goes through the M3 check.
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto x = [g placeholderWithShape:@[@16] dataType:f32 name:nil];
    auto y = [g subtractionWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:1 dataType:f32] name:nil];
    auto buf = buffer(x.shape);
    auto input = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:x.shape dataType:f32];
    std::fill_n((float *)buf.contents,16,1.0001f);
    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        auto out = [g runWithMTLCommandQueue:q feeds:@{x:input} targetTensors:@[y] targetOperations:nil][y];
        ok &= !strcmp(decision().reason,"mismatch") && profile().submissions == 1 && read(out)[0] == 1.0001f-1;
    }
    printf("%s finite mismatch stays on GPU\n",ok?"PASS":"FAIL");
    return failed || !ok;
}

static int refusals() {
    auto g = [MPSGraph new];
    auto q = [device newCommandQueue];
    auto sh = @[@4,@8];
    auto x = [g placeholderWithShape:sh dataType:f32 name:nil];
    auto y = [g reLUWithTensor:x name:nil];
    auto input = data(sh);
    auto run = [&](Data td, Tensor target) {
        [g runWithMTLCommandQueue:q feeds:@{x:td} targetTensors:@[target] targetOperations:nil];
        return decision();
    };
    auto high = [g additionWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:1e6 dataType:f32] name:nil];
    bool ok = !strcmp(run(input,high).reason,"constant-range");
    auto mem = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    auto padded = [[MPSGraphTensorData alloc] initWithMTLBuffer:mem shape:sh dataType:f32 rowBytes:64];
    auto nd = [[MPSGraphTensorData alloc] initWithMPSNDArray:input.mpsndarray];
    auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:4 columns:8 rowBytes:32 dataType:f32];
    auto matrix = [[MPSMatrix alloc] initWithBuffer:mem offset:32 descriptor:desc];
    auto md = [[MPSGraphTensorData alloc] initWithMPSMatrix:matrix rank:2];
    auto ns = [[MPSGraphTensorData alloc] initWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
                data:[NSData dataWithBytes:mem.contents length:128] shape:sh dataType:f32];
    for (Data td in @[padded,nd,md,ns]) ok &= !strcmp(run(td,y).reason,"untracked-or-layout");
    auto exec = [MPSGraphExecutionDescriptor new];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    exec.completionHandler = ^(Results r,NSError *err) {
        if (!err && r[y]) dispatch_semaphore_signal(sem);
    };
    [g runAsyncWithMTLCommandQueue:q feeds:@{x:input} targetTensors:@[y] targetOperations:nil executionDescriptor:exec];
    ok &= !strcmp(decision().reason,"async-encode-or-descriptor");
    ok &= !dispatch_semaphore_wait(sem,dispatch_time(DISPATCH_TIME_NOW,5*NSEC_PER_SEC));
    auto q2 = [device newCommandQueue];
    auto cb = [q2 commandBuffer];
    [cb enqueue];
    auto d = run(input,y);
    ok &= !strcmp(d.reason,"outstanding-command-buffer");
    [cb commit]; [cb waitUntilCompleted];
    printf("%s out-of-range, padded, NDArray, matrix offset, NSData, callback and outstanding queue\n",ok?"PASS":"FAIL");
    return !ok;
}
#endif

#include "Policy.hpp"
#include "Waiting.hpp"

static int basic() {
    auto g = [MPSGraph new];
    auto shape = @[@4,@8];
    auto x = [g placeholderWithShape:shape dataType:f32 name:nil];
    auto y = [g reLUWithTensor:x name:nil];
    return check("relu",g,@{x:data(shape)},@[y]) ? 0 : 1;
}
int main(int argc, const char **argv) { @autoreleasepool {
    setbuf(stdout,nullptr);
    if (!setup()) { puts("FAIL no offload plug-in or Metal device"); return 2; }
#if OPD_NPU_SIMULATOR
    if ((argc == 2 || argc == 3) && !strcmp(argv[1],"plans"))
        return networks(nullptr,argc == 3 ? @(argv[2]) : @"build/npu/metal-plans");
    if (argc > 1 && !strcmp(argv[1],"off")) return 0;
    if (argc == 2 && !strcmp(argv[1],"startup")) return startup();
    if (argc > 2 && !strcmp(argv[1],"fault")) return fault(argv[2]);
#endif
    if (argc == 2 && !strcmp(argv[1],"no-daemon")) { noDaemon = true; return cases(); }
    if (!gpuOnly && !waitForReady()) return 1;
    if ((argc == 2 || argc == 3) && !strcmp(argv[1],"bench")) return networks(argc == 3 ? argv[2] : nullptr);
    if ((argc == 2 || argc == 3) && !strcmp(argv[1],"review")) return review(argc == 3 ? argv[2] : nullptr);
    if (argc > 1 && !strcmp(argv[1],"matrix")) return matrices();
    if ((argc == 2 || argc == 3) && !strcmp(argv[1],"variants")) {
        int failed = 0;
        for (int batch : {2,3}) @autoreleasepool {
            if (argc == 2 || !strcmp(argv[2],"small")) failed |= cases(batch);
            if (argc == 2 || strcmp(argv[2],"small")) failed |= networks(argc == 3 ? argv[2] : nullptr,nil,batch);
        }
        return failed;
    }
#if OPD_NPU_SIMULATOR
    if (argc > 1 && !strcmp(argv[1],"stress")) return stress();
    if (argc == 2 && !strcmp(argv[1],"storage")) return outputStorage();
    if (argc > 1 && !strcmp(argv[1],"varied")) return varied();
    if (argc > 1 && !strcmp(argv[1],"threads")) return threads();
    if (argc > 1 && !strcmp(argv[1],"ranges")) return ranges();
    if (argc > 1 && !strcmp(argv[1],"refusals")) return refusals();
#endif
    if (argc == 2 && !strcmp(argv[1],"precision")) return precision();
    if (argc == 2 && !strcmp(argv[1],"waiting")) return waiting();
#if OPD_NPU_SIMULATOR
    if (argc == 2 && !strcmp(argv[1],"rechecks")) return rechecks();
#else
    if (argc == 2 && !strcmp(argv[1],"implicit")) return implicitSubmission();
#endif
    if (argc == 1) return cases();
    if (argc == 2 && !strcmp(argv[1],"basic")) return basic();
    fprintf(stderr,"usage: npu_metal_check [no-daemon | matrix | precision | waiting | review [name] | implicit | variants [small|name] | bench [name]]\nbench names:");
    for (auto &w : workloads) fprintf(stderr," %s",w.name);
    fputc('\n',stderr);
    return 64;
} }
