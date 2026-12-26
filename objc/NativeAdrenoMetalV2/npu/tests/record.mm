// SPDX-License-Identifier: MIT
#import <uuid/uuid.h>
#import <Foundation/Foundation.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

int main() { @autoreleasepool {
    auto d = MTLCreateSystemDefaultDevice();
    if (!d) return 2;
    auto q = [d newCommandQueue];
    auto shape = @[@2,@2];
    auto type = MPSDataTypeFloat32;
    float values[] = {1,2,-3,4};
    auto buf = [d newBufferWithBytes:values length:sizeof(values) options:MTLResourceStorageModeShared];
    auto x = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:shape dataType:type];
    auto g = [MPSGraph new];
    auto a = [g placeholderWithShape:shape dataType:type name:@"do-not-record"];
    auto c = [g constantWithData:[NSData dataWithBytes:values length:sizeof(values)] shape:shape dataType:type];
    auto y = [g reLUWithTensor:[g additionWithPrimaryTensor:a secondaryTensor:c name:nil] name:nil];
    auto feeds = @{a:x};
    auto check = [](MPSGraphTensorData *r) {
        float z[4] = {};
        [r.mpsndarray readBytes:z strideBytes:nullptr];
        assert(z[0] == 2 && z[1] == 4 && z[2] == 0 && z[3] == 8);
    };
    check([g runWithMTLCommandQueue:q feeds:feeds targetTensors:@[y] targetOperations:nil][y]);
    check([g runWithFeeds:feeds targetTensors:@[y] targetOperations:nil][y]);
    auto desc = [MPSGraphExecutionDescriptor new];
    desc.waitUntilCompleted = YES;
    check([g runAsyncWithMTLCommandQueue:q feeds:feeds targetTensors:@[y] targetOperations:nil executionDescriptor:desc][y]);
    auto cb = [[MPSCommandBuffer alloc] initWithCommandBuffer:q.commandBuffer];
    auto out = [g encodeToCommandBuffer:cb feeds:feeds targetTensors:@[y] targetOperations:nil executionDescriptor:nil];
    [cb commit]; [cb waitUntilCompleted]; check(out[y]);
    auto compiled = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:d]
                                   feeds:@{a:[[MPSGraphShapedType alloc] initWithShape:shape dataType:type]}
                           targetTensors:@[y] targetOperations:nil compilationDescriptor:nil];
    check([compiled runWithMTLCommandQueue:q inputsArray:@[x] resultsArray:nil executionDescriptor:nil].firstObject);
    auto mb = [q commandBuffer];
    auto mat = [MPSMatrixDescriptor matrixDescriptorWithRows:2 columns:2 rowBytes:8 dataType:type];
    auto src = [[MPSMatrix alloc] initWithBuffer:buf descriptor:mat];
    auto dst = [[MPSMatrix alloc] initWithDevice:d descriptor:mat];
    auto mm = [[MPSMatrixMultiplication alloc] initWithDevice:d resultRows:2 resultColumns:2 interiorColumns:2];
    [mm encodeToCommandBuffer:mb leftMatrix:src rightMatrix:src resultMatrix:dst];
    auto nd = [MPSNDArrayDescriptor descriptorWithDataType:type shape:shape];
    auto arr = [[MPSNDArray alloc] initWithDevice:d descriptor:nd];
    [arr writeBytes:values strideBytes:nullptr];
    auto dest = [[MPSNDArray alloc] initWithDevice:d descriptor:nd];
    auto nm = [[MPSNDArrayMatrixMultiplication alloc] initWithDevice:d sourceCount:2];
    [nm encodeToCommandBuffer:mb sourceArrays:@[arr,arr] destinationArray:dest];
    [mb commit]; [mb waitUntilCompleted];
    if (mb.error) return 1;
    puts("PASS recorder workload");
} }
