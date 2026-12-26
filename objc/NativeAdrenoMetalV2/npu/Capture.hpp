// SPDX-License-Identifier: MIT
// MPSGraph builder coverage and tensor-data initializer hooks adapted from
// X1ENpuOffload.hpp at eaa3489. Copyright (c) 2026 sqlsec and the Snapdragon Hackintosh contributors.
#pragma once
#include "Graph.hpp"
#include "EntryPoints.hpp"
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

namespace nm_npu {
static char nodeKey, bufferKey, executableKey;
static std::atomic<Key> serial{1};
static Shape shapeOf(NSArray<NSNumber *> *shape) {
    if (!shape) return {-1};
    Shape result;
    for (NSNumber *d in shape) result.push_back(d.longLongValue);
    return result;
}
} // namespace nm_npu

@interface NMNPUNode : NSObject {
@public
    std::shared_ptr<const nm_npu::Node> node;
}
@end
@implementation NMNPUNode
@end

// Use the init method family on both sides of the exchange: init consumes
// self and may return a different object. Associate only dense, direct buffers.
@interface NMNPUInit : NSObject
- (id)initNMNPUBuffer:(id<MTLBuffer>)b shape:(NSArray *)sh dataType:(MPSDataType)dt;
- (id)initNMNPUBuffer:(id<MTLBuffer>)b shape:(NSArray *)sh dataType:(MPSDataType)dt rowBytes:(NSUInteger)rb;
@end
@implementation NMNPUInit
- (id)initNMNPUBuffer:(id<MTLBuffer>)b shape:(NSArray *)sh dataType:(MPSDataType)dt {
    id r = [self initNMNPUBuffer:b shape:sh dataType:dt];
    if (r) objc_setAssociatedObject(r, &nm_npu::bufferKey, b, OBJC_ASSOCIATION_RETAIN);
    return r;
}
- (id)initNMNPUBuffer:(id<MTLBuffer>)b shape:(NSArray *)sh dataType:(MPSDataType)dt rowBytes:(NSUInteger)rb {
    id r = [self initNMNPUBuffer:b shape:sh dataType:dt rowBytes:rb];
    BOOL dense = rb == [sh.lastObject unsignedIntegerValue] * ((dt & 255) / 8);
    if (r) objc_setAssociatedObject(r, &nm_npu::bufferKey, dense ? b : nil, OBJC_ASSOCIATION_RETAIN);
    return r;
}
@end

namespace nm_npu {
static std::shared_ptr<const Node> captured(id tensor) {
    NMNPUNode *box = objc_getAssociatedObject(tensor, &nodeKey);
    return box ? box->node : nullptr;
}
static void addNode(MPSGraphTensor *out, Op kind, uint32_t mode, NSArray *args) {
    if (!out || out.operation.controlDependencies.count || captured(out)) return;
    auto node = std::make_shared<Node>();
    auto &op = node->op;
    op.kind = kind;
    op.mode = mode;
    op.out_tensor = serial++;
    op.out_shape = shapeOf(out.shape);
    op.out_dtype = out.dataType;
    if (op.out_dtype != fp32 && op.out_dtype != fp16 && op.out_dtype != i32 &&
        !(kind == Op::Compare && op.out_dtype == MPSDataTypeBool)) return;
    auto input = [&](id t) {
        auto n = captured(t);
        if (!n) return false;
        op.in_tensors.push_back(n->op.out_tensor);
        node->inputs.push_back(n);
        return true;
    };
    unsigned inputs = 1;
    switch (kind) {
        case Op::Placeholder: inputs = 0; break;
        case Op::ConstScalar:
        case Op::ConstData: {
            inputs = 0;
            node->constant = std::make_shared<Constant>();
            auto &c = *node->constant;
            c.dataType = out.dataType;
            c.shape = op.out_shape;
            c.is_scalar = kind == Op::ConstScalar;
            if (c.is_scalar) c.scalar_val = [args[0] doubleValue];
            else {
                NSData *data = args[0];
                if (!data.length || data.length > maxBytes) return;
                auto p = static_cast<const uint8_t *>(data.bytes);
                c.bytes.assign(p,p+data.length);
            }
            break;
        }
        case Op::Conv2D: case Op::DWConv2D:
        case Op::AvgPool2D: case Op::MaxPool2D: {
            bool pool = kind == Op::AvgPool2D || kind == Op::MaxPool2D;
            inputs = pool ? 1 : 2;
            MPSGraphConvolution2DOpDescriptor *d = args[inputs];
            if (!d || d.strideInX > 65535 || d.strideInY > 65535 || d.paddingStyle > 2 ||
                d.paddingLeft > 65535 || d.paddingRight > 65535 || d.paddingTop > 65535 || d.paddingBottom > 65535) return;
            op.sx = d.strideInX; op.sy = d.strideInY;
            op.dx = d.dilationRateInX; op.dy = d.dilationRateInY;
            op.pL = d.paddingLeft; op.pR = d.paddingRight; op.pT = d.paddingTop; op.pB = d.paddingBottom;
            op.dataLayout = d.dataLayout; op.padStyle = d.paddingStyle;
            if (pool) {
                MPSGraphPooling2DOpDescriptor *p = args[1];
                if (p.ceilMode || p.includeZeroPadToAverage || op.dx != 1 || op.dy != 1) return;
                op.kW = p.kernelWidth; op.kH = p.kernelHeight;
            } else {
                if (kind == Op::Conv2D) op.groups = d.groups;
                op.weightsLayout = d.weightsLayout;
            }
            break;
        }
        case Op::Add: case Op::Sub: case Op::Mul: case Op::Div: case Op::Min: case Op::Max:
        case Op::MatMul: case Op::Compare: inputs = 2; break;
        case Op::Clamp: case Op::Select: inputs = 3; break;
        case Op::BatchNorm: inputs = 5; op.epsilon = [args[5] floatValue]; break;
        case Op::Concat:
            inputs = 0;
            for (id t in args[0]) if (!input(t)) return;
            op.axis = [args[1] longLongValue];
            break;
        case Op::Gather:
            if ([args[3] unsignedIntegerValue]) return;
            inputs = 2; op.axis = [args[2] longLongValue]; break;
        case Op::Slice: op.sliceStart = [args[2] longLongValue]; [[fallthrough]];
        case Op::Reduce: case Op::SoftMax:
            if ([args[1] isKindOfClass:NSArray.class]) {
                if ([args[1] count] != 1) return;
                op.axis = [[args[1] firstObject] longLongValue];
            } else op.axis = [args[1] longLongValue];
            break;
        case Op::Transpose:
            if (args.count == 3) op.permutation = shapeOf(args[1]);
            else {
                size_t a = [args[1] unsignedIntegerValue], b = [args[2] unsignedIntegerValue];
                for (size_t i = 0; i < op.out_shape.size(); ++i) op.permutation.push_back(i);
                if (a >= op.permutation.size() || b >= op.permutation.size()) return;
                std::swap(op.permutation[a],op.permutation[b]);
            }
            break;
        case Op::Pad: {
            op.padMode = [args[1] longLongValue];
            if (op.padMode == MPSGraphPaddingModeZero) op.padMode = 0;
            else if (op.padMode == MPSGraphPaddingModeConstant) op.padConstVal = [args[4] doubleValue];
            else if (op.padMode != MPSGraphPaddingModeReflect && op.padMode != MPSGraphPaddingModeClampToEdge) return;
            if (!(std::abs(op.padConstVal) <= 65504)) return;
            auto l = shapeOf(args[2]), r = shapeOf(args[3]);
            if (l.size() != 4 || r.size() != 4) return;
            for (int i = 0; i < 4; ++i) {
                if (l[i] < 0 || r[i] < 0 || l[i] > 65535 || r[i] > 65535) return;
                op.leftPad[i] = l[i]; op.rightPad[i] = r[i];
            }
            break;
        }
        case Op::Resize:
            op.resizeMode = [args[2] unsignedIntValue]; op.centerResult = [args[3] boolValue];
            op.alignCorners = [args[4] boolValue]; op.dataLayout = [args[5] unsignedIntValue]; break;
        case Op::DepthToSpace2D:
            if ([args[1] intValue] != 2 || [args[2] intValue] != 1 || [args[3] intValue] != 3) return;
            op.blockSize = [args[4] unsignedIntValue]; op.usePixelShuffle = [args[5] boolValue]; break;
        default: break;
    }
    for (unsigned i = 0; i < inputs; ++i) if (!input(args[i])) return;
    NMNPUNode *box = [NMNPUNode new];
    box->node = std::move(node);
    objc_setAssociatedObject(out,&nodeKey,box,OBJC_ASSOCIATION_RETAIN);
}
static id box(id a) { return a ?: NSNull.null; }
template<class T> static id box(T a) { return @(a); }
template<class... Args> static void capture(const char *name, Op kind, uint32_t mode = 0) {
    Class graph = objc_getClass("MPSGraph");
    hook(graph, name, [=](IMP p, SEL sel) {
        return ^id(id g, Args... args) {
            using Fn = id (*)(id, SEL, Args...);
            Scope scope;
            id t = Fn(p)(g,sel,args...);
            if (depth == 1 && object_getClass(g) == graph) addNode(t, kind, mode, @[box(args)...]);
            return t;
        };
    });
}
static void installBuilders() {
    Class td = objc_getClass("MPSGraphTensorData");
    for (auto suffix : {"", "rowBytes:"}) {
        SEL a = sel_registerName((std::string("initWithMTLBuffer:shape:dataType:")+suffix).c_str());
        SEL b = sel_registerName((std::string("initNMNPUBuffer:shape:dataType:")+suffix).c_str());
        Method m = class_getInstanceMethod(td,a);
        if (m && class_addMethod(td,b,class_getMethodImplementation(NMNPUInit.class,b),method_getTypeEncoding(m)))
            method_exchangeImplementations(m,class_getInstanceMethod(td,b));
    }
    capture<id,id>("placeholderWithShape:name:", Op::Placeholder);
    capture<id,MPSDataType,id>("placeholderWithShape:dataType:name:", Op::Placeholder);
    capture<id,id,MPSDataType>("constantWithData:shape:dataType:", Op::ConstData);
    capture<double,MPSDataType>("constantWithScalar:dataType:", Op::ConstScalar);
    capture<double,id,MPSDataType>("constantWithScalar:shape:dataType:", Op::ConstScalar);
    capture<id,id,id,id>("convolution2DWithSourceTensor:weightsTensor:descriptor:name:", Op::Conv2D);
    capture<id,id,id,id>("depthwiseConvolution2DWithSourceTensor:weightsTensor:descriptor:name:", Op::DWConv2D);
    capture<id,id,id>("avgPooling2DWithSourceTensor:descriptor:name:", Op::AvgPool2D);
    capture<id,id,id>("maxPooling2DWithSourceTensor:descriptor:name:", Op::MaxPool2D);
    capture<id,id,id>("matrixMultiplicationWithPrimaryTensor:secondaryTensor:name:", Op::MatMul);
    capture<id,id,id>("additionWithPrimaryTensor:secondaryTensor:name:", Op::Add);
    capture<id,id,id>("subtractionWithPrimaryTensor:secondaryTensor:name:", Op::Sub);
    capture<id,id,id>("multiplicationWithPrimaryTensor:secondaryTensor:name:", Op::Mul);
    capture<id,id,id>("divisionWithPrimaryTensor:secondaryTensor:name:", Op::Div);
    capture<id,id,id>("minimumWithPrimaryTensor:secondaryTensor:name:", Op::Min);
    capture<id,id,id>("maximumWithPrimaryTensor:secondaryTensor:name:", Op::Max);
    capture<id,id>("reLUWithTensor:name:", Op::ReLU);
    capture<id,id>("tanhWithTensor:name:", Op::Tanh);
    capture<id,id>("negativeWithTensor:name:", Op::Unary, X1E_NPU_ACT_NEG);
    capture<id,id>("absoluteWithTensor:name:", Op::Unary, X1E_NPU_ACT_ABS);
    capture<id,id>("squareRootWithTensor:name:", Op::Unary, X1E_NPU_ACT_SQRT);
    capture<id,id>("reciprocalSquareRootWithTensor:name:", Op::Unary, X1E_NPU_ACT_RSQRT);
    capture<id,id>("exponentWithTensor:name:", Op::Unary, X1E_NPU_ACT_EXP);
    capture<id,id>("sigmoidWithTensor:name:", Op::Unary, X1E_NPU_ACT_SIGMOID);
    capture<id,id,id,id>("clampWithTensor:minValueTensor:maxValueTensor:name:", Op::Clamp);
    capture<id,id,id>("lessThanWithPrimaryTensor:secondaryTensor:name:", Op::Compare, X1E_NPU_CMP_LT);
    capture<id,id,id>("greaterThanWithPrimaryTensor:secondaryTensor:name:", Op::Compare, X1E_NPU_CMP_GT);
    capture<id,id,id>("greaterThanOrEqualToWithPrimaryTensor:secondaryTensor:name:", Op::Compare, X1E_NPU_CMP_GE);
    capture<id,id,id>("equalWithPrimaryTensor:secondaryTensor:name:", Op::Compare, X1E_NPU_CMP_EQ);
    capture<id,id,id,id>("selectWithPredicateTensor:truePredicateTensor:falsePredicateTensor:name:", Op::Select, X1E_NPU_CMP_SELECT);
    capture<id,id,id,id,id,float,id>("normalizationWithTensor:meanTensor:varianceTensor:gammaTensor:betaTensor:epsilon:name:", Op::BatchNorm);
    capture<id,NSInteger,id>("reductionMaximumWithTensor:axis:name:", Op::Reduce, X1E_NPU_RED_MAX);
    capture<id,NSInteger,id>("reductionArgMaximumWithTensor:axis:name:", Op::Reduce, X1E_NPU_RED_ARGMAX);
    capture<id,NSInteger,id>("reductionSumWithTensor:axis:name:", Op::Reduce, X1E_NPU_RED_SUM);
    capture<id,id,id>("meanOfTensor:axes:name:", Op::Reduce, X1E_NPU_RED_MEAN);
    capture<id,id,NSUInteger,NSUInteger,id>("gatherWithUpdatesTensor:indicesTensor:axis:batchDimensions:name:", Op::Gather);
    capture<id,NSInteger,id>("concatTensors:dimension:name:", Op::Concat);
    capture<id,NSUInteger,NSInteger,NSInteger,id>("sliceTensor:dimension:start:length:name:", Op::Slice);
    capture<id,id,id>("reshapeTensor:withShape:name:", Op::Reshape);
    capture<id,id,id>("tileTensor:withMultiplier:name:", Op::Tile);
    capture<id,id,id>("transposeTensor:permutation:name:", Op::Transpose);
    capture<id,NSUInteger,NSUInteger,id>("transposeTensor:dimension:withDimension:name:", Op::Transpose);
    capture<id,MPSGraphPaddingMode,id,id,double,id>("padTensor:withPaddingMode:leftPadding:rightPadding:constantValue:name:", Op::Pad);
    capture<id,id,MPSGraphResizeMode,BOOL,BOOL,MPSGraphTensorNamedDataLayout,id>("resizeTensor:size:mode:centerResult:alignCorners:layout:name:", Op::Resize);
    capture<id,NSUInteger,NSUInteger,NSUInteger,NSUInteger,BOOL,id>("depthToSpace2DTensor:widthAxis:heightAxis:depthAxis:blockSize:usePixelShuffleOrder:name:", Op::DepthToSpace2D);
    capture<id,NSInteger,id>("softMaxWithTensor:axis:name:", Op::SoftMax);
    hook(objc_getClass("MPSGraph"), "compileWithDevice:feeds:targetTensors:targetOperations:compilationDescriptor:", [](IMP p, SEL s) {
        return ^id(id g,id d,id f,id t,id o,id desc) {
            using Fn = id (*)(id,SEL,id,id,id,id,id);
            id e = Fn(p)(g,s,d,f,t,o,desc);
            // A fast-math hint (including the Winograd-only FP16 bit) is
            // not consent to change the precision of graph inputs/outputs.
            MPSGraphCompilationDescriptor *options = desc;
            if (e && !depth && ![o count] && !options.compilationCompletionHandler &&
                !options.callables.count && object_getClass(g) == objc_getClass("MPSGraph"))
                objc_setAssociatedObject(e,&executableKey,@YES,OBJC_ASSOCIATION_RETAIN);
            return e;
        };
    });
}
} // namespace nm_npu
