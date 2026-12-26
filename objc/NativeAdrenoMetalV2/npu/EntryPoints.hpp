// SPDX-License-Identifier: MIT
#pragma once
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#include <string>

namespace nm_npu {
enum class Kind { Graph, Executable, Matrix, NDMatrix };
struct Call {
    Kind kind;
    id receiver;
    SEL selector;
    id queue;
    id feeds;
    id targets;
    id operations;
    id results;
    id descriptor;
};
using Original = id (^)(void);
using Interceptor = id (*)(const Call &, Original);

// Capture the previous IMP and selector per installation. In particular an
// inherited NDArray method must never be replaced on the multiary base class.
template<class Factory>
static void hook(Class cls, const char *name, Factory factory) {
    SEL sel = sel_registerName(name);
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;
    IMP before = method_getImplementation(m);
    IMP after = imp_implementationWithBlock(factory(before, sel));
    class_replaceMethod(cls, sel, after, method_getTypeEncoding(m));
}

static thread_local unsigned depth;
struct Scope {
    Scope() { ++depth; }
    ~Scope() { --depth; }
};

static void installEntries(Interceptor intercept) {
    Class graph = objc_getClass("MPSGraph");
    Class exe = objc_getClass("MPSGraphExecutable");
    Class mm = objc_getClass("MPSMatrixMultiplication");
    Class nd = objc_getClass("MPSNDArrayMatrixMultiplication");
    using Run3 = id (*)(id, SEL, id, id, id);
    using Run4 = id (*)(id, SEL, id, id, id, id);
    using Run5 = id (*)(id, SEL, id, id, id, id, id);
    using Void3 = void (*)(id, SEL, id, id, id);
    using Void4 = void (*)(id, SEL, id, id, id, id);
    using Void5 = void (*)(id, SEL, id, id, id, id, id);
    hook(graph, "runWithFeeds:targetTensors:targetOperations:", [=](IMP p, SEL s) {
        return ^id(id g, id f, id t, id o) {
            return intercept({Kind::Graph,g,s,nil,f,t,o,nil,nil}, ^id{ return Run3(p)(g,s,f,t,o); });
        };
    });
    hook(graph, "runAsyncWithFeeds:targetTensors:targetOperations:executionDescriptor:", [=](IMP p, SEL s) {
        return ^id(id g, id f, id t, id o, id d) {
            return intercept({Kind::Graph,g,s,nil,f,t,o,nil,d}, ^id{ return Run4(p)(g,s,f,t,o,d); });
        };
    });
    hook(graph, "runWithMTLCommandQueue:feeds:targetTensors:targetOperations:", [=](IMP p, SEL s) {
        return ^id(id g, id q, id f, id t, id o) {
            return intercept({Kind::Graph,g,s,q,f,t,o,nil,nil}, ^id{ return Run4(p)(g,s,q,f,t,o); });
        };
    });
    hook(graph, "runWithMTLCommandQueue:feeds:targetOperations:resultsDictionary:", [=](IMP p, SEL s) {
        return ^(id g, id q, id f, id o, id r) {
            intercept({Kind::Graph,g,s,q,f,nil,o,r,nil}, ^id{ (Void4(p))(g,s,q,f,o,r); return nil; });
        };
    });
    for (auto prefix : {"runAsyncWithMTLCommandQueue:", "runAsyncWithMTL4CommandQueue:", "encodeToCommandBuffer:"}) {
        hook(graph, (std::string(prefix)+"feeds:targetTensors:targetOperations:executionDescriptor:").c_str(), [=](IMP p, SEL s) {
            return ^id(id g, id q, id f, id t, id o, id d) {
                return intercept({Kind::Graph,g,s,q,f,t,o,nil,d}, ^id{ return Run5(p)(g,s,q,f,t,o,d); });
            };
        });
        hook(graph, (std::string(prefix)+"feeds:targetOperations:resultsDictionary:executionDescriptor:").c_str(), [=](IMP p, SEL s) {
            return ^(id g, id q, id f, id o, id r, id d) {
                intercept({Kind::Graph,g,s,q,f,nil,o,r,d}, ^id{ (Void5(p))(g,s,q,f,o,r,d); return nil; });
            };
        });
    }
    for (auto prefix : {"runWithMTLCommandQueue:", "runAsyncWithMTLCommandQueue:", "runWithMTL4CommandQueue:",
                        "runAsyncWithMTL4CommandQueue:", "encodeToCommandBuffer:"}) {
        hook(exe, (std::string(prefix)+"inputsArray:resultsArray:executionDescriptor:").c_str(), [=](IMP p, SEL s) {
            return ^id(id g, id q, id f, id r, id d) {
                return intercept({Kind::Executable,g,s,q,f,nil,nil,r,d}, ^id{ return Run4(p)(g,s,q,f,r,d); });
            };
        });
    }
    hook(mm, "encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:", [=](IMP p, SEL s) {
        return ^(id m, id q, id a, id b, id r) {
            intercept({Kind::Matrix,m,s,q,@[a,b],nil,nil,r,nil}, ^id{ (Void4(p))(m,s,q,a,b,r); return nil; });
        };
    });
    hook(nd, "encodeToCommandBuffer:sourceArrays:", [=](IMP p, SEL s) {
        return ^id(id m, id q, id a) {
            using Fn = id (*)(id, SEL, id, id);
            return intercept({Kind::NDMatrix,m,s,q,a,nil,nil,nil,nil}, ^id{ return Fn(p)(m,s,q,a); });
        };
    });
    for (auto name : {"encodeToCommandBuffer:sourceArrays:destinationArray:",
                      "encodeWithMTL4CommandEncoder:sourceArrays:destinationArray:"}) {
        hook(nd, name, [=](IMP p, SEL s) {
            return ^(id m, id q, id a, id r) {
                intercept({Kind::NDMatrix,m,s,q,a,nil,nil,r,nil}, ^id{ (Void3(p))(m,s,q,a,r); return nil; });
            };
        });
    }
    hook(nd, "encodeToCommandBuffer:sourceArrays:resultState:outputStateIsTemporary:", [=](IMP p, SEL s) {
        return ^id(id m, id q, id a, id __autoreleasing *state, BOOL temp) {
            using Fn = id (*)(id, SEL, id, id, id __autoreleasing *, BOOL);
            return intercept({Kind::NDMatrix,m,s,q,a,nil,nil,nil,nil}, ^id{ return Fn(p)(m,s,q,a,state,temp); });
        };
    });
    hook(nd, "encodeToCommandBuffer:sourceArrays:resultState:destinationArray:", [=](IMP p, SEL s) {
        return ^(id m, id q, id a, id state, id r) {
            intercept({Kind::NDMatrix,m,s,q,a,nil,nil,r,nil}, ^id{ (Void4(p))(m,s,q,a,state,r); return nil; });
        };
    });
    hook(nd, "encodeToCommandEncoder:commandBuffer:sourceArrays:destinationArray:", [=](IMP p, SEL s) {
        return ^(id m, id enc, id q, id a, id r) {
            intercept({Kind::NDMatrix,m,s,q,a,nil,nil,r,nil}, ^id{ (Void4(p))(m,s,enc,q,a,r); return nil; });
        };
    });
}
} // namespace nm_npu
