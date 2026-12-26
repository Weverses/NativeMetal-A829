// SPDX-License-Identifier: MIT
// Standalone, opt-in trace. Never serialize descriptions, names, buffers or tensor contents.
#import <uuid/uuid.h>
#import <Foundation/Foundation.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import "EntryPoints.hpp"
#include <cmath>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

namespace nm_npu {
static int fd = -1;
static std::mutex lock;
static char nodeKey, idKey, countKey, compiledKey;

static NSNumber *identity(id value) {
    std::lock_guard guard(lock);
    static uint64_t next;
    NSNumber *n = objc_getAssociatedObject(value, &idKey);
    if (!n) {
        n = @(++next);
        objc_setAssociatedObject(value, &idKey, n, OBJC_ASSOCIATION_RETAIN);
    }
    return n;
}
static id number(double x) {
    return std::isfinite(x) ? (id)@(x) : NSNull.null;
}
static NSDictionary *summary(double lo, double hi, double avg) {
    return @{@"min":number(lo), @"max":number(hi), @"mean":number(avg)};
}
template<class T> static double load(const uint8_t *p) {
    T v;
    memcpy(&v, p, sizeof v);
    return v;
}
static NSDictionary *summarize(NSData *data, MPSDataType type, NSArray *shape) {
    NSUInteger n = 1;
    for (NSNumber *dim in shape) {
        if (dim.longLongValue <= 0 || __builtin_mul_overflow(n, dim.unsignedIntegerValue, &n)) return @{};
    }
    unsigned bits = type & 255;
    if (!bits || n > data.length * 8 / bits) return @{};
    const auto *bytes = (const uint8_t *)data.bytes;
    double min = INFINITY, max = -INFINITY, sum = 0;
    for (NSUInteger i = 0; i < n; ++i) {
        const auto *p = bytes + i * bits / 8;
        double x;
        switch (type) {
            case MPSDataTypeFloat32: x = load<float>(p); break;
            case MPSDataTypeFloat16: x = load<__fp16>(p); break;
            case MPSDataTypeBFloat16: {
                uint32_t b = uint32_t(*p | (p[1] << 8)) << 16;
                x = load<float>((const uint8_t *)&b); break;
            }
            case MPSDataTypeInt8: x = load<int8_t>(p); break;
            case MPSDataTypeInt16: x = load<int16_t>(p); break;
            case MPSDataTypeInt32: x = load<int32_t>(p); break;
            case MPSDataTypeInt64: x = load<int64_t>(p); break;
            case MPSDataTypeBool:
            case MPSDataTypeUInt8: x = *p; break;
            case MPSDataTypeUInt16: x = load<uint16_t>(p); break;
            case MPSDataTypeUInt32: x = load<uint32_t>(p); break;
            case MPSDataTypeUInt64: x = load<uint64_t>(p); break;
            case MPSDataTypeInt4: case MPSDataTypeUInt4: case MPSDataTypeInt2: case MPSDataTypeUInt2: {
                int v = (*p >> ((i * bits) % 8)) & ((1 << bits) - 1);
                if ((type & MPSDataTypeSignedBit) && v >= (1 << (bits-1))) v -= 1 << bits;
                x = v; break;
            }
            default: return summary(NAN, NAN, NAN);
        }
        min = std::min(min, x); max = std::max(max, x); sum += x;
    }
    return summary(min, max, sum / n);
}

static id numeric(id value) {
    if ([value isKindOfClass:NSNumber.class]) return std::isfinite([value doubleValue]) ? value : NSNull.null;
    if ([value isKindOfClass:NSArray.class]) {
        for (id v in value) if (![v isKindOfClass:NSNumber.class] || !std::isfinite([v doubleValue])) return nil;
        return [value copy];
    }
    return nil;
}
static NSDictionary *attributes(id descriptor) {
    NSMutableDictionary *attrs = [NSMutableDictionary dictionary];
    for (Class c = object_getClass(descriptor); c && c != NSObject.class; c = class_getSuperclass(c)) {
        unsigned n;
        objc_property_t *props = class_copyPropertyList(c, &n);
        for (unsigned i = 0; i < n; ++i) {
            NSString *key = @(property_getName(props[i]));
            if ([descriptor respondsToSelector:NSSelectorFromString(key)]) {
                id v = numeric([descriptor valueForKey:key]);
                if (v) attrs[key] = v;
            }
        }
        free(props);
    }
    return attrs;
}
static NSDictionary *spec(id value) {
    if ([value isKindOfClass:MPSMatrix.class]) {
        MPSMatrix *m = value;
        return @{@"shape":@[@(m.matrices),@(m.rows),@(m.columns)], @"type":@(m.dataType),
                 @"rowBytes":@(m.rowBytes), @"matrixBytes":@(m.matrixBytes), @"offset":@(m.offset)};
    }
    if ([value isKindOfClass:MPSNDArray.class]) {
        MPSNDArray *a = value;
        NSMutableArray *shape = [NSMutableArray array];
        for (NSUInteger i = a.numberOfDimensions; i; --i) [shape addObject:@([a lengthOfDimension:i-1])];
        return @{@"shape":shape, @"type":@(a.dataType)};
    }
    MPSGraphTensor *t = value; // Tensor and TensorData both expose shape and dataType.
    return @{@"shape":t.shape ?: (id)NSNull.null, @"type":@(t.dataType)};
}

// The associated DAG holds only immutable metadata, never the graph or its tensors.
static NSDictionary *node(id output);
static void inputsOf(id arg, NSMutableArray *parents) {
    if ([arg isKindOfClass:MPSGraphTensor.class] || [arg isKindOfClass:MPSGraphOperation.class])
        [parents addObject:node(arg)];
    else if ([arg isKindOfClass:NSArray.class])
        for (id item in arg) inputsOf(item, parents);
}
static NSDictionary *makeNode(id output, NSString *op, NSDictionary *attrs, NSArray *parents) {
    NSMutableDictionary *row = [@{@"id":identity(output), @"op":op, @"attributes":attrs,
                                    @"inputs":[parents valueForKeyPath:@"row.id"]} mutableCopy];
    if ([output isKindOfClass:MPSGraphTensor.class]) [row addEntriesFromDictionary:spec(output)];
    NSDictionary *entry = @{@"row":row, @"parents":parents};
    objc_setAssociatedObject(output, &nodeKey, entry, OBJC_ASSOCIATION_RETAIN);
    return entry;
}
static NSDictionary *node(id output) {
    NSDictionary *entry = objc_getAssociatedObject(output, &nodeKey);
    if (entry) return entry;
    MPSGraphOperation *op = [output isKindOfClass:MPSGraphTensor.class] ? [output operation] : output;
    NSMutableArray *parents = [NSMutableArray array];
    inputsOf(op.inputTensors, parents);
    inputsOf(op.controlDependencies, parents);
    return makeNode(output, NSStringFromClass(op.class), @{}, parents);
}
static void recordBuilder(id output, SEL sel, NSArray *args) {
    NSString *name = NSStringFromSelector(sel);
    NSArray *keys = [name componentsSeparatedByString:@":"];
    NSMutableDictionary *attrs = [NSMutableDictionary dictionary];
    NSMutableArray *parents = [NSMutableArray array];
    if ([name hasPrefix:@"constantWithScalar:"]) {
        double v = [args[0] doubleValue];
        attrs[@"constant"] = summary(v,v,v);
    } else if ([name hasPrefix:@"constantWithRealPart:"]) {
        double v = hypot([args[0] doubleValue], [args[1] doubleValue]);
        attrs[@"magnitude"] = summary(v,v,v);
    } else if ([name hasPrefix:@"constantWithData:"] || [name hasPrefix:@"variableWithData:"]) {
        attrs[@"constant"] = summarize(args[0], (MPSDataType)[args[2] unsignedIntValue], args[1]);
    } else {
        for (NSUInteger i = 0; i < args.count; ++i) {
            id arg = args[i];
            inputsOf(arg, parents);
            id v = numeric(arg);
            if (v) attrs[keys[i]] = v;
            else if ([NSStringFromClass([arg class]) hasSuffix:@"Descriptor"]) attrs[keys[i]] = attributes(arg);
        }
    }
    for (id obj in [output isKindOfClass:NSArray.class] ? output : @[output]) {
        if ([obj isKindOfClass:MPSGraphTensor.class] || [obj isKindOfClass:MPSGraphOperation.class])
            makeNode(obj, name, attrs, parents);
    }
}
static id box(id x) { return x ?: NSNull.null; }
template<class T> static id box(T x) { return @(x); }
template<class... Args> static void builder(const char *name) {
    hook(MPSGraph.class, name, [](IMP p, SEL s) {
        return ^id(id g, Args... args) {
            using Fn = id (*)(id, SEL, Args...);
            Scope scope;
            id output = Fn(p)(g,s,args...);
            if (depth == 1 && output) {
                @try { recordBuilder(output, s, @[box(args)...]); }
                @catch (NSException *) {} // Observation must never turn a successful call into a failure.
            }
            return output;
        };
    });
}

static void collect(NSDictionary *entry, NSMutableSet *seen, NSMutableArray *ops) {
    NSNumber *key = entry[@"row"][@"id"];
    if ([seen containsObject:key]) return;
    [seen addObject:key];
    for (id parent in entry[@"parents"]) collect(parent, seen, ops);
    [ops addObject:entry[@"row"]];
}
static NSDictionary *graphSpec(NSArray *targets, NSArray *operations) {
    NSMutableArray *ops = [NSMutableArray array], *ids = [NSMutableArray array], *controls = [NSMutableArray array];
    NSMutableSet *seen = [NSMutableSet set];
    for (id t in targets) { collect(node(t), seen, ops); [ids addObject:identity(t)]; }
    for (id op in operations) { collect(node(op), seen, ops); [controls addObject:identity(op)]; }
    return @{@"operators":ops, @"target_ids":ids, @"target_operations":controls};
}
static NSArray *io(id values, NSArray *keys) {
    NSMutableArray *out = [NSMutableArray array];
    BOOL dict = [values isKindOfClass:NSDictionary.class];
    if (dict) keys = [values allKeys];
    for (NSUInteger i = 0; i < [values count]; ++i) {
        NSMutableDictionary *d = [spec(dict ? values[keys[i]] : [(NSArray *)values objectAtIndex:i]) mutableCopy];
        if (i < keys.count) d[@"id"] = identity(keys[i]);
        [out addObject:d];
    }
    return out;
}
static NSArray *origin(MTLOrigin o) { return @[@(o.x),@(o.y),@(o.z)]; }
static void emit(const Call &c, id result, uint64_t start, uint64_t elapsed) {
    id g = c.receiver;
    NSMutableDictionary *row = [@{@"graph":identity(g), @"api":NSStringFromSelector(c.selector),
        @"class":NSStringFromClass([g class]), @"start_ns":@(start), @"call_ns":@(elapsed), @"pid":@(getpid())} mutableCopy];
    if (c.kind == Kind::Graph) {
        [row addEntriesFromDictionary:graphSpec(c.targets ?: [c.results allKeys], c.operations)];
        row[@"feeds"] = io(c.feeds,nil);
        row[@"targets"] = io(c.results ?: result,nil);
    } else if (c.kind == Kind::Executable) {
        MPSGraphExecutable *e = g;
        NSDictionary *meta = objc_getAssociatedObject(g, &compiledKey);
        [row addEntriesFromDictionary:meta ?: graphSpec(e.targetTensors,nil)];
        row[@"feeds"] = io(c.feeds,e.feedTensors);
        row[@"targets"] = io(c.results ?: result,e.targetTensors);
    } else {
        row[@"feeds"] = io(c.feeds,nil);
        row[@"targets"] = io(@[c.results ?: result],nil);
        NSMutableDictionary *attrs = [NSMutableDictionary dictionary];
        if (c.kind == Kind::Matrix) {
            MPSMatrixMultiplication *m = g;
            attrs[@"origins"] = @[origin(m.leftMatrixOrigin),origin(m.rightMatrixOrigin),origin(m.resultMatrixOrigin)];
            attrs[@"batchStart"] = @(m.batchStart); attrs[@"batchSize"] = @(m.batchSize);
            for (NSString *k in @[@"M",@"N",@"K",@"alpha",@"beta",@"transA",@"transB"])
                if ([m respondsToSelector:NSSelectorFromString(k)]) attrs[k] = numeric([m valueForKey:k]);
        } else {
            MPSNDArrayMatrixMultiplication *m = g;
            attrs[@"alpha"] = number(m.alpha); attrs[@"beta"] = number(m.beta);
        }
        row[@"operators"] = @[@{@"op":row[@"class"], @"attributes":attrs}];
    }
    std::lock_guard guard(lock);
    NSNumber *count = @([objc_getAssociatedObject(g,&countKey) unsignedLongLongValue]+1);
    objc_setAssociatedObject(g,&countKey,count,OBJC_ASSOCIATION_RETAIN);
    row[@"call"] = count;
    NSMutableData *line = [[NSJSONSerialization dataWithJSONObject:row options:0 error:nil] mutableCopy];
    [line appendBytes:"\n" length:1];
    for (NSUInteger pos = 0; pos < line.length;) {
        ssize_t n = write(fd, (const char *)line.bytes + pos, line.length-pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        pos += n;
    }
}
static id trace(const Call &c, Original original) {
    if (depth) return original();
    Scope scope;
    uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    id result = original();
    uint64_t elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
    int saved = errno;
    @autoreleasepool {
        @try { emit(c,result,start,elapsed); }
        @catch (NSException *) {}
    }
    errno = saved;
    return result;
}
__attribute__((constructor)) static void installRecorder() {
    const char *path = getenv("NM_NPU_RECORD");
    if (!path || !*path) return;
    fd = open(path, O_WRONLY|O_CREAT|O_APPEND|O_CLOEXEC|O_NOFOLLOW, 0600);
    if (fd < 0) { perror("NM_NPU_RECORD"); return; }
    @autoreleasepool {
#include "Builders.inc"
        hook(MPSGraph.class, "compileWithDevice:feeds:targetTensors:targetOperations:compilationDescriptor:", [](IMP p, SEL s) {
            return ^id(id g,id d,id f,id t,id o,id desc) {
                using Fn = id (*)(id,SEL,id,id,id,id,id);
                id e = Fn(p)(g,s,d,f,t,o,desc);
                if (e && !depth) {
                    @try { objc_setAssociatedObject(e,&compiledKey,graphSpec(t,o),OBJC_ASSOCIATION_RETAIN); }
                    @catch (NSException *) {}
                }
                return e;
            };
        });
        installEntries(trace);
    }
}
} // namespace nm_npu
