// SPDX-License-Identifier: MIT
#pragma once

namespace nm_npu {
// Only a plain commandBuffer whose first and only operation is GEMM may
// take this path. Buffer contents can change between encoding and commit.
// Keep a snapshot of the kernel, not of the data or the command buffer.
struct MatrixView {
    id<MTLBuffer> buffer = nil;
    MPSNDArray *array = nil;
    size_t offset = 0;
    uint32_t rows = 0, columns = 0, type = 0;

    bool describe(id m, bool nd) {
        if (nd) {
            array = m;
            if (object_getClass(m) != objc_getClass("MPSNDArray") || array.numberOfDimensions != 2) return false;
            buffer = array.userBuffer;
            type = array.dataType;
            rows = [array lengthOfDimension:1];
            columns = [array lengthOfDimension:0];
        } else {
            MPSMatrix *matrix = m;
            if (object_getClass(m) != objc_getClass("MPSMatrix") || matrix.matrices != 1) return false;
            buffer = matrix.data; offset = matrix.offset; type = matrix.dataType;
            rows = matrix.rows; columns = matrix.columns;
            if (matrix.rowBytes != size_t(columns)*((type & 255)/8)) return false;
        }
        size_t n = count({rows,columns});
        return n && (type == fp32 || type == fp16) && buffer && buffer.device == selectedDevice &&
               buffer.storageMode == MTLStorageModeShared && offset <= buffer.length &&
               n*((type & 255)/8) <= buffer.length-offset && buffer.contents;
    }
    void read(void *dst) const {
        if (array) [array readBytes:dst strideBytes:nullptr];
        else memcpy(dst,(const char *)buffer.contents+offset,size_t(rows)*columns*((type & 255)/8));
    }
    void write(void *src) const {
        if (array) [array writeBytes:src strideBytes:nullptr];
        else memcpy((char *)buffer.contents+offset,src,size_t(rows)*columns*((type & 255)/8));
    }
};
struct MatrixJob {
    id original = nil, kernel = nil;
    NSArray *sources = nil;
    id destination = nil;
    MatrixView views[3];
    bool nd = false;
    uint64_t setup = 0;

    bool prepare(const Call &c) {
        nd = c.kind == Kind::NDMatrix;
        if ([c.feeds count] != 2 || !c.results ||
            object_getClass(c.receiver) != objc_getClass(nd ? "MPSNDArrayMatrixMultiplication" : "MPSMatrixMultiplication"))
            return false;
        if (nd && strcmp(sel_getName(c.selector),"encodeToCommandBuffer:sourceArrays:destinationArray:")) return false;
        sources = [c.feeds copy]; destination = c.results;
        original = c.receiver;
        if (!views[0].describe(sources[0],nd) || !views[1].describe(sources[1],nd) ||
            !views[2].describe(destination,nd)) return false;
        auto &a = views[0], &b = views[1], &out = views[2];
        if (a.columns != b.rows || a.rows != out.rows || b.columns != out.columns ||
            a.type != b.type || a.type != out.type || a.buffer == out.buffer || b.buffer == out.buffer) return false;
        if (nd) {
            MPSNDArrayMatrixMultiplication *m = original;
            if (m.alpha != 1 || m.beta != 0) return false;
        } else {
            MPSMatrixMultiplication *m = original;
            for (NSString *key in @[@"M",@"N",@"K",@"alpha",@"beta",@"transA",@"transB"])
                if (![m respondsToSelector:NSSelectorFromString(key)]) return false;
            if (m.batchStart || !m.batchSize || [[m valueForKey:@"M"] unsignedLongValue] != a.rows ||
                [[m valueForKey:@"N"] unsignedLongValue] != b.columns || [[m valueForKey:@"K"] unsignedLongValue] != a.columns ||
                [[m valueForKey:@"transA"] boolValue] || [[m valueForKey:@"transB"] boolValue] ||
                [[m valueForKey:@"alpha"] doubleValue] != 1 || [[m valueForKey:@"beta"] doubleValue] != 0) return false;
            for (auto o : {m.leftMatrixOrigin,m.rightMatrixOrigin,m.resultMatrixOrigin})
                if (o.x || o.y || o.z) return false;
        }
        kernel = [original copy];
        return kernel != nil;
    }
    void encode(id<MTLCommandBuffer> cb) const {
        if (nd) [(MPSNDArrayMatrixMultiplication *)kernel encodeToCommandBuffer:cb sourceArrays:sources destinationArray:destination];
        else [(MPSMatrixMultiplication *)kernel encodeToCommandBuffer:cb leftMatrix:sources[0] rightMatrix:sources[1] resultMatrix:destination];
    }
    bool build(Plan &p, bool allowFP32) const {
        Graph graph;
        for (unsigned i = 0; i < 3; ++i) {
            auto &v = views[i];
            Slot s{i+1,{v.rows,v.columns},v.type};
            Operation op{};
            op.out_tensor = s.key; op.out_shape = s.shape; op.out_dtype = v.type;
            if (i == 2) {
                op.kind = Op::MatMul; op.in_tensors = {1,2}; p.outputs.push_back(s);
            } else { op.kind = Op::Placeholder; p.inputs.push_back(s); }
            graph.ops.push_back(op);
        }
        return compile(graph,p,allowFP32);
    }
};

static char pendingKey;
static Class commandClass;
static void commitMatrix(const MatrixJob &, id<MTLCommandBuffer>, Original);
using Pending = void (^)(id<MTLCommandBuffer>, Original);
static bool deferMatrix(const Call &c) {
    auto start = now();
    id<MTLCommandBuffer> cb = c.queue;
    if (object_getClass(cb) != commandClass || objc_getAssociatedObject(cb,&pendingKey) != NSNull.null ||
        cb.device != selectedDevice || cb.status != MTLCommandBufferStatusNotEnqueued || !cb.retainedReferences) return false;
    MatrixJob job;
    if (!job.prepare(c)) return false;
    job.setup = now()-start;
    Pending pending = ^(id<MTLCommandBuffer> buffer, Original commit) {
        Scope scope;
        if (commit && idle()) commitMatrix(job,buffer,commit);
        else {
            job.encode(buffer);
            if (commit) commit();
        }
    };
    objc_setAssociatedObject(cb,&pendingKey,pending,OBJC_ASSOCIATION_COPY);
    return true;
}
static bool flush(id cb, Original commit = nil) {
    id state = objc_getAssociatedObject(cb,&pendingKey);
    if (!state) return false;
    objc_setAssociatedObject(cb,&pendingKey,nil,OBJC_ASSOCIATION_RETAIN);
    if (state == NSNull.null) return false;
    ((Pending)state)(cb,commit);
    return true;
}

template<class Ret, class... Args> static void dirty(const char *name) {
    hook(commandClass,name,[](IMP p, SEL s) {
        return ^Ret(id cb, Args... args) {
            flush(cb);
            using Fn = Ret (*)(id,SEL,Args...);
            return Fn(p)(cb,s,args...);
        };
    });
}
static void installMatrix(Class cbClass) {
    commandClass = cbClass;
    hook(queueClass,"commandBuffer",[](IMP p, SEL s) {
        return ^id(id q) {
            using Fn = id (*)(id,SEL);
            id cb = Fn(p)(q,s);
            if (!depth && cb && object_getClass(q) == queueClass && object_getClass(cb) == commandClass &&
                [(id<MTLCommandQueue>)q device] == selectedDevice)
                objc_setAssociatedObject(cb,&pendingKey,NSNull.null,OBJC_ASSOCIATION_RETAIN);
            return cb;
        };
    });
    // Any other work (including a later handler) materializes the pending
    // encode in its original position and permanently disqualifies this CB.
    for (auto name : {"blitCommandEncoder","computeCommandEncoder","resourceStateCommandEncoder",
                      "accelerationStructureCommandEncoder"}) dirty<id>(name);
    for (auto name : {"blitCommandEncoderWithDescriptor:","computeCommandEncoderWithDescriptor:",
                      "renderCommandEncoderWithDescriptor:","parallelRenderCommandEncoderWithDescriptor:",
                      "resourceStateCommandEncoderWithDescriptor:","accelerationStructureCommandEncoderWithDescriptor:"})
        dirty<id,id>(name);
    dirty<id,MTLDispatchType>("computeCommandEncoderWithDispatchType:");
    for (auto name : {"addScheduledHandler:","addCompletedHandler:","presentDrawable:","encodeConditionalAbortEvent:"})
        dirty<void,id>(name);
    dirty<void,id,double>("presentDrawable:atTime:");
    dirty<void,id,double>("presentDrawable:afterMinimumDuration:");
    dirty<void,id,id>("presentDrawable:options:");
    dirty<void,id,uint64_t>("encodeSignalEvent:value:");
    dirty<void,id,uint64_t>("encodeWaitForEvent:value:");
    dirty<void>("enqueue");
#if OPD_NPU_SIMULATOR
    dirty<BOOL>("commitAndWaitUntilSubmitted");
    hook(commandClass,"commit",[](IMP p, SEL s) {
        return ^(id cb) {
            using Fn = void (*)(id,SEL);
            Original submit = ^id{ (Fn(p))(cb,s); return nil; };
            if (!flush(cb,submit)) submit();
        };
    });
#else
    // NativeMetal commits explicitly and from both implicit waits here.
    // Materialize pending encoding before the queue snapshots its work;
    // don't count the buffer itself as a predecessor of its own GEMM.
    hook(queueClass,"_commitBuffer:preferInline:",[](IMP p, SEL s) {
        return ^(id q, id cb, BOOL preferInline) {
            using Fn = void (*)(id,SEL,id,BOOL);
            Original submit = ^id{
                tracking(cb);
                (Fn(p))(q,s,cb,preferInline);
                return nil;
            };
            if (!flush(cb,submit)) submit();
        };
    });
#endif
}
} // namespace nm_npu
