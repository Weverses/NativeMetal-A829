// SPDX-License-Identifier: MIT
#pragma once

// The independent GPU check has a private, persistent destination. It is
// neither a timed output nor a fifth transient 16 MiB buffer at GEMM2048.
struct Benchmark {
    bool reuse;
    NSArray<MPSGraphTensor *> *keys;
    NSMutableDictionary *feeds = nil, *reference = [NSMutableDictionary dictionary];
    NSMutableArray<id<MTLBuffer>> *inputs = nil;
    std::vector<double> inputAlloc, gpu, npu, outputAlloc, unpack;
    unsigned hits = 0, allocations = 0;

    Benchmark(bool reuse, NSArray *keys, Tensor target) : reuse(reuse), keys(keys) {
        reference[target] = data(target.shape);
        if (reuse) allocate();
    }
    void allocate() {
        inputs = [NSMutableArray array];
        feeds = [NSMutableDictionary dictionary];
        for (Tensor t in keys) {
            auto b = [device newBufferWithLength:count(t.shape)*4 options:MTLResourceStorageModeShared];
            [inputs addObject:b];
            feeds[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:t.shape dataType:f32];
        }
    }
    double prepare(unsigned sample) {
        double cost = 0;
        if (!reuse) {
            uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
            allocate();
            cost = (clock_gettime_nsec_np(CLOCK_MONOTONIC)-start)/1000.;
        }
        // The two programs consume identical data in placeholder order.
        // Random-number generation isn't part of inference.
        for (unsigned i = 0; i < keys.count; ++i)
            randomInput(inputs[i].contents,count(keys[i].shape),f32,sample,i);
        return cost;
    }
    void oracle(MPSGraph *g, id<MTLCommandQueue> q) {
        @autoreleasepool {
            auto desc = [MPSGraphExecutionDescriptor new];
            desc.waitUntilCompleted = YES;
            [g runAsyncWithMTLCommandQueue:q feeds:feeds targetOperations:nil resultsDictionary:reference
                       executionDescriptor:desc];
        }
    }
    void finish(int index, double cost, const NMNPUDecision &d, const NMNPUSample &s) {
        if (!reuse) { inputs = nil; feeds = nil; }
        if (!index || index > 3 || !strcmp(d.reason,"EAGAIN")) return;
        inputAlloc.push_back(cost);
        if (!d.compared) return;
        // Charge the same actual caller allocation to both paired samples
        // before taking a median. Driver-created outputs are already timed.
        gpu.push_back(cost+s.gpu_us);
        npu.push_back(cost+s.npu_us);
        outputAlloc.push_back(s.output_alloc_us);
        unpack.push_back(s.unpack_us);
        hits += s.private_hits;
        allocations += s.allocations;
    }
    void print(double &gpuTime, double &npuTime) const {
        printf(" buffers=%s input_alloc=%.1fus",reuse?"reuse":"fresh",median(inputAlloc));
        if (gpu.size() != 3) return;
        printf(" gpu_run=%.1fus npu_run=%.1fus output_alloc=%.1fus unpack=%.1fus private_hits=%u allocations=%u",
               gpuTime,npuTime,median(outputAlloc),median(unpack),hits,allocations);
        gpuTime = median(gpu);
        npuTime = median(npu);
    }
};
