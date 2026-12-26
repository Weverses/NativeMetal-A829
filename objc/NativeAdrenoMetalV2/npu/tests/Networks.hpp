// SPDX-License-Identifier: MIT
// Deterministic inference workloads, not trained models. Keep construction
// outside the timed section, including conversion of constants into NSData.
#pragma once

struct Network {
    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    NSMutableArray<MPSGraphTensor *> *keys = [NSMutableArray array];
    bool exportInputs = false;
    std::mt19937 rng{1731};

    Tensor input(NSArray *shape) {
        auto t = [g placeholderWithShape:shape dataType:f32 name:nil];
        [keys addObject:t];
        if (!exportInputs) {
            // Preserve the exported weight stream without retaining a set
            // of unused template buffers for the life of each benchmark.
            rng.discard(count(shape));
            return t;
        }
        auto b = buffer(shape);
        auto *x = (float *)b.contents;
        for (size_t i = 0; i < count(shape); ++i) x[i] = float(int(rng()%2049)-1024)/1024.f;
        feeds[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:shape dataType:f32];
        return t;
    }
    Tensor filters(NSArray *shape, int fanIn) {
        std::vector<float> w(count(shape));
        float gain = std::sqrt(6.f/fanIn);
        for (float &x : w) x = gain * (float(rng())/2147483648.f-1.f);
        return [g constantWithData:[NSData dataWithBytes:w.data() length:w.size()*4] shape:shape dataType:f32];
    }
    Tensor layer(Tensor x, int channels, int k = 1, int stride = 1, bool relu = true) {
        int c = x.shape.lastObject.intValue;
        auto d = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:stride strideInY:stride
            dilationRateInX:1 dilationRateInY:1 groups:1 paddingStyle:MPSGraphPaddingStyleTF_SAME
            dataLayout:nhwc weightsLayout:hwio];
        auto w = filters(@[@(k),@(k),@(c),@(channels)],k*k*c);
        Tensor y = [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:d name:nil];
        return relu ? [g reLUWithTensor:y name:nil] : y;
    }
    Tensor spatial(Tensor x, int stride = 1) {
        auto d = [MPSGraphDepthwiseConvolution2DOpDescriptor descriptorWithStrideInX:stride strideInY:stride
            dilationRateInX:1 dilationRateInY:1 paddingLeft:0 paddingRight:0 paddingTop:0 paddingBottom:0
            paddingStyle:MPSGraphPaddingStyleTF_SAME dataLayout:nhwc weightsLayout:hwio];
        Tensor w = filters(@[@3,@3,x.shape.lastObject,@1],9);
        auto y = [g depthwiseConvolution2DWithSourceTensor:x weightsTensor:w descriptor:d name:nil];
        return [g reLUWithTensor:y name:nil];
    }
    Tensor up(Tensor x, int n) {
        return [g resizeTensor:x size:@[@(n),@(n)] mode:MPSGraphResizeBilinear
                centerResult:YES alignCorners:NO layout:nhwc name:nil];
    }
    Tensor superResolution(Tensor x, int n) {
        // Keep the large image at 32 channels. At 256 use three expanded
        // 64-channel spatial blocks, then project to four RGB subpixels.
        x = layer(x,32,3);
        for (int i = 0; i < 3; ++i) {
            if (n <= 256) x = layer(x,64);
            x = layer(spatial(x),32);
        }
        return shuffle(g,layer(x,12,1,1,false),true);
    }
    Tensor backbone(Tensor x) {
        x = layer(x,32,3,2);
        for (int c : {64,128,128,256,256,512,512,512,512,512,512,1024,1024}) {
            int stride = c > x.shape.lastObject.intValue && c > 64 ? 2 : 1;
            x = layer(spatial(x,stride),c);
        }
        return pool(g,x,false,x.shape[1].intValue);
    }
    Tensor segmentation(Tensor x, int n) {
        auto skip = layer(x,24,3,2);
        x = layer(spatial(skip,2),48);
        x = layer(spatial(x,2),96);
        for (int i = 0; i < 3; ++i) x = layer(spatial(x),96);
        x = up(layer(x,24),skip.shape[1].intValue);
        x = [g concatTensors:@[x,skip] dimension:3 name:nil];
        x = layer(spatial(x),32);
        return [g softMaxWithTensor:up(layer(x,8,1,1,false),n) axis:3 name:nil];
    }
    Tensor landmarks(Tensor x) {
        x = layer(x,24,3,2);
        for (int c : {32,48,64,96}) {
            x = layer(spatial(x,2),c);
            x = layer(spatial(x),c);
        }
        NSNumber *batch = x.shape[0];
        int features = int(count(x.shape)/batch.unsignedIntegerValue);
        x = [g reshapeTensor:x withShape:@[batch,@(features)] name:nil];
        auto w = filters(@[@(features),@136],features);
        x = [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w name:nil];
        return [g reshapeTensor:x withShape:@[batch,@68,@2] name:nil];
    }
};

enum class Family { SR, Mobile, Segmentation, Face, Gemm };
struct Workload {
    const char *name;
    Family family;
    int size;
    Tensor make(Network &net, int batch = 1) const {
        if (family == Family::Gemm) {
            auto shape = batch == 1 ? @[@(size),@(size)] : @[@(batch),@(size),@(size)];
            auto a = net.input(shape), b = net.input(shape);
            return [net.g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
        }
        auto x = net.input(@[@(batch),@(size),@(size),@3]);
        switch (family) {
            case Family::SR: return net.superResolution(x,size);
            case Family::Mobile: return net.backbone(x);
            case Family::Segmentation: return net.segmentation(x,size);
            case Family::Face: return net.landmarks(x);
            default: return nil;
        }
    }
};
static constexpr Workload workloads[] = {
    {"sr256",Family::SR,256}, {"sr512",Family::SR,512},
    {"mobile192",Family::Mobile,192}, {"mobile224",Family::Mobile,224},
    {"seg256",Family::Segmentation,256}, {"seg512",Family::Segmentation,512},
    {"face192",Family::Face,192}, {"gemm512",Family::Gemm,512},
    {"gemm1024",Family::Gemm,1024}, {"gemm2048",Family::Gemm,2048}
};
